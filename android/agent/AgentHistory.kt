package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import android.content.Context
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.put
import javax.inject.Inject
import javax.inject.Singleton

/** One row of the chat as it is kept on the phone: who said it, the text, and a file to open, if any. */
data class StoredMessage(val role: String, val text: String, val filePath: String? = null)

/**
 * The chat shown on the agent screen, kept across app restarts.
 *
 * This is what the user sees, not what the model remembers: the conversation with the server
 * starts fresh after a restart. Only the newest [LIMIT] rows are kept. Passwords are never in
 * a row, because they never pass through the chat.
 */
@Singleton
class AgentHistory @Inject constructor(@ApplicationContext context: Context) {

    private val prefs = context.getSharedPreferences("pdf_agent_history", Context.MODE_PRIVATE)

    fun load(): List<StoredMessage> = try {
        val rows = Json.parseToJsonElement(prefs.getString(KEY, "[]") ?: "[]") as? JsonArray
        rows.orEmpty().mapNotNull { row ->
            val o = row as? JsonObject ?: return@mapNotNull null
            val role = (o["role"] as? JsonPrimitive)?.contentOrNull ?: return@mapNotNull null
            val text = (o["text"] as? JsonPrimitive)?.contentOrNull ?: return@mapNotNull null
            StoredMessage(role, text, (o["file"] as? JsonPrimitive)?.contentOrNull)
        }
    } catch (e: Exception) {
        emptyList()  // a damaged history must not stop the screen from opening
    }

    fun save(messages: List<StoredMessage>) {
        val rows = JsonArray(messages.takeLast(LIMIT).map { m ->
            buildJsonObject {
                put("role", m.role)
                put("text", m.text)
                m.filePath?.let { put("file", it) }
            }
        })
        prefs.edit().putString(KEY, rows.toString()).apply()
    }

    fun clear() = prefs.edit().remove(KEY).apply()

    private companion object {
        const val KEY = "messages"
        const val LIMIT = 200
    }
}
