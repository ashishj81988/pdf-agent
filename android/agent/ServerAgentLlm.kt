package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.put
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import javax.inject.Inject
import javax.inject.Singleton

/**
 * The agent's brain on a server (server/ in this repo). The app sends the command, the server
 * answers with the tool calls the model wants, the app runs them and posts the results back.
 *
 * The prompt and the tool descriptions live on the server, so they can change without an app
 * release. The app only says which tools it is able to run.
 */
@Singleton
class ServerAgentLlm @Inject constructor(
    private val settings: AgentSettings
) : AgentLlm {

    // systemPrompt and the tool descriptions are deliberately not sent: in this mode the server owns them.
    override fun newSession(systemPrompt: String, tools: List<ToolSpec>): AgentSession =
        ServerSession(settings.serverUrl, settings.serverToken, tools.map { it.name })
}

private class ServerSession(
    private val baseUrl: String,
    private val token: String,
    private val toolNames: List<String>
) : AgentSession {

    private var sessionId: String? = null

    override suspend fun send(userText: String): LlmReply {
        val id = sessionId ?: start().also { sessionId = it }
        return post("/v1/sessions/$id/messages", buildJsonObject { put("text", userText) }).toReply()
    }

    override suspend fun sendToolResults(results: List<ToolResult>): LlmReply {
        val id = sessionId ?: throw IOException("The server session was not started.")
        val body = buildJsonObject {
            put("results", JsonArray(results.map { r ->
                buildJsonObject { put("name", r.name); put("payload", r.payload) }
            }))
        }
        return post("/v1/sessions/$id/tool-results", body).toReply()
    }

    private suspend fun start(): String {
        val body = buildJsonObject { put("client_tools", JsonArray(toolNames.map { JsonPrimitive(it) })) }
        val response = post("/v1/sessions", body)
        return (response["session_id"] as? JsonPrimitive)?.contentOrNull
            ?: throw IOException("The server did not return a session id.")
    }

    private fun JsonObject.toReply(): LlmReply {
        val calls = (this["tool_calls"] as? JsonArray).orEmpty().mapNotNull { item ->
            val call = item as? JsonObject ?: return@mapNotNull null
            val name = (call["name"] as? JsonPrimitive)?.contentOrNull ?: return@mapNotNull null
            ToolCall(name, call["args"] as? JsonObject ?: JsonObject(emptyMap()))
        }
        return LlmReply((this["reply"] as? JsonPrimitive)?.contentOrNull, calls)
    }

    private suspend fun post(path: String, body: JsonObject): JsonObject = withContext(Dispatchers.IO) {
        if (token.isBlank()) throw IOException("No server token is set. Open the agent's server settings.")
        val connection = try {
            URL(baseUrl + path).openConnection() as HttpURLConnection
        } catch (e: Exception) {
            throw IOException("The server address is not valid: $baseUrl")
        }
        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 8_000
            connection.readTimeout = 90_000  // a model call on the server can take a while
            connection.doOutput = true
            connection.setRequestProperty("Content-Type", "application/json")
            connection.setRequestProperty("Authorization", "Bearer $token")
            connection.setRequestProperty("X-User-Id", AgentSettings.USER_ID)
            connection.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }

            val status = connection.responseCode
            val stream = if (status in 200..299) connection.inputStream else connection.errorStream
            val text = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
            val json = runCatching { Json.parseToJsonElement(text) as? JsonObject }.getOrNull()
            if (status !in 200..299) {
                // FastAPI puts the reason in "detail".
                val detail = (json?.get("detail") as? JsonPrimitive)?.contentOrNull ?: text.take(200)
                throw IOException("Agent server answered $status: $detail")
            }
            json ?: throw IOException("The agent server sent an answer that is not JSON.")
        } catch (e: java.net.ConnectException) {
            throw IOException("Cannot reach the agent server at $baseUrl. Is it running, and is the address in the settings right?")
        } catch (e: java.net.SocketTimeoutException) {
            throw IOException("The agent server at $baseUrl did not answer in time.")
        } finally {
            connection.disconnect()
        }
    }
}

/** This user's tokens for today are spent (server/app/usage.py). Unlike [isRateLimited], a minute's wait does not help. */
internal fun Exception.isDailyLimit(): Boolean = "Daily limit reached" in message.orEmpty()

/** A request the server or the model behind it refused because too many were sent. */
internal fun Exception.isRateLimited(): Boolean {
    val text = message.orEmpty()
    return "429" in text || "quota" in text.lowercase() || "RESOURCE_EXHAUSTED" in text
}

/** The model behind the server is overloaded; trying again in a minute usually works. */
internal fun Exception.isBusy(): Boolean {
    val text = message.orEmpty().lowercase()
    return "503" in text || "overloaded" in text || "unavailable" in text
}
