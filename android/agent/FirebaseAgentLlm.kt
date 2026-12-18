package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import com.google.firebase.Firebase
import com.google.firebase.ai.Chat
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.FunctionDeclaration
import com.google.firebase.ai.type.FunctionResponsePart
import com.google.firebase.ai.type.GenerateContentResponse
import com.google.firebase.ai.type.GenerativeBackend
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.Tool
import com.google.firebase.ai.type.content
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.withTimeoutOrNull
import java.io.IOException
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import javax.inject.Inject
import javax.inject.Singleton

/** Gemini through Firebase AI Logic (Gemini Developer API backend). */
@Singleton
class FirebaseAgentLlm @Inject constructor() : AgentLlm {

    override fun newSession(systemPrompt: String, tools: List<ToolSpec>): AgentSession {
        val model = Firebase.ai(backend = GenerativeBackend.googleAI()).generativeModel(
            modelName = MODEL_NAME,
            systemInstruction = content { text(systemPrompt) },
            tools = listOf(Tool.functionDeclarations(tools.map { it.toDeclaration() }))
        )
        return FirebaseSession(model.startChat())
    }

    companion object {
        // Model names are retired on a schedule. Check the supported list in the Firebase
        // AI Logic docs before each release; moving this to Remote Config avoids an app update.
        // gemini-3.8-flash on the no-cost tier answered "overloaded", then hit its 5 requests per
        // minute limit, then stopped answering (8 Dec 2026). The lite model is the test alternative.
        const val MODEL_NAME = "gemini-3.5-flash-lite"
    }
}

private class FirebaseSession(private val chat: Chat) : AgentSession {

    override suspend fun send(userText: String): LlmReply =
        retryWhenBusy { chat.sendMessage(userText) }.toReply()

    override suspend fun sendToolResults(results: List<ToolResult>): LlmReply =
        retryWhenBusy {
            chat.sendMessage(
                content("user") { results.forEach { part(FunctionResponsePart(it.name, it.payload)) } }
            )
        }.toReply()
}

/**
 * The model answers "overloaded" (HTTP 503) when it has no capacity, which is common on the
 * no-cost tier. That is temporary, so wait and retry twice before giving up. A failed
 * sendMessage does not add to the chat history, so repeating it is safe.
 */
private suspend fun <T> retryWhenBusy(block: suspend () -> T): T {
    var waitMs = 1_500L
    repeat(2) {
        try {
            return withDeadline(block)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (!e.isBusy()) throw e
            delay(waitMs)
            waitMs *= 3
        }
    }
    return withDeadline(block)
}

/**
 * A model call that never answers would leave the screen on "Working..." for good.
 * withTimeoutOrNull (not withTimeout) so the timeout surfaces as an ordinary error
 * instead of looking like a cancelled coroutine.
 */
private suspend fun <T> withDeadline(block: suspend () -> T): T =
    withTimeoutOrNull(REQUEST_TIMEOUT_MS) { block() }
        ?: throw IOException("The AI service did not answer in ${REQUEST_TIMEOUT_MS / 1000} seconds.")

private const val REQUEST_TIMEOUT_MS = 45_000L

/** The per-minute or per-day request limit of the plan was hit. Retrying at once only burns more quota. */
internal fun Exception.isRateLimited(): Boolean {
    val text = message.orEmpty()
    return text.contains("quota", ignoreCase = true) || text.contains("rate limit", ignoreCase = true)
}

internal fun Exception.isBusy(): Boolean {
    val text = message.orEmpty()
    return text.contains("overloaded", ignoreCase = true) || text.contains("unavailable", ignoreCase = true)
}

private fun GenerateContentResponse.toReply(): LlmReply =
    LlmReply(text, functionCalls.map { ToolCall(it.name, JsonObject(it.args)) })

/** JSON Schema (how the tools are written) to the Firebase Schema type. */
private fun ToolSpec.toDeclaration(): FunctionDeclaration {
    val properties = parameters["properties"] as? JsonObject ?: JsonObject(emptyMap())
    val required = parameters.requiredNames()
    return FunctionDeclaration(
        name = name,
        description = description,
        parameters = properties.mapValues { (_, v) -> (v as JsonObject).toSchema() },
        optionalParameters = properties.keys.filter { it !in required }
    )
}

private fun JsonObject.requiredNames(): Set<String> =
    (this["required"] as? JsonArray)?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }?.toSet() ?: emptySet()

// Only type, description, enum, items, properties and required are carried over;
// the Gemini API ignores or rejects the rest (minimum, maximum, minItems).
private fun JsonObject.toSchema(): Schema {
    val description = (this["description"] as? JsonPrimitive)?.contentOrNull
    return when ((this["type"] as? JsonPrimitive)?.contentOrNull) {
        "integer" -> Schema.integer(description)
        "number" -> Schema.double(description)
        "boolean" -> Schema.boolean(description)
        "array" -> Schema.array((this["items"] as JsonObject).toSchema(), description)
        "object" -> {
            val properties = this["properties"] as? JsonObject ?: JsonObject(emptyMap())
            val required = requiredNames()
            Schema.obj(
                properties = properties.mapValues { (_, v) -> (v as JsonObject).toSchema() },
                optionalProperties = properties.keys.filter { it !in required },
                description = description
            )
        }
        else -> {
            val values = (this["enum"] as? JsonArray)?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
            if (values.isNullOrEmpty()) Schema.string(description) else Schema.enumeration(values, description)
        }
    }
}
