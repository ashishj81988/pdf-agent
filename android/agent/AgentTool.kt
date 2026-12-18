package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonObjectBuilder
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File

/**
 * One tool the LLM may call. [parameters] is a JSON Schema object, the format
 * every tool-calling LLM API (Gemini, Claude, OpenAI) accepts.
 */
data class ToolSpec(
    val name: String,
    val description: String,
    val parameters: JsonObject
)

/** What goes back to the LLM after a tool ran. */
sealed class ToolOutcome {
    data class Success(val data: JsonObject) : ToolOutcome()
    data class Failure(val message: String) : ToolOutcome()

    fun toJson(): JsonObject = when (this) {
        is Success -> buildJsonObject { put("ok", true); put("result", data) }
        is Failure -> buildJsonObject { put("ok", false); put("error", message) }
    }
}

/** Asks the user for a password in the app UI. Passwords never go to the LLM. */
typealias PasswordProvider = suspend (reason: String) -> String?

/** [location] is a content:// string for a picked file, or an absolute path for a tool output. */
data class WorkspaceFile(val id: String, val location: String, val name: String)

/**
 * Files of one agent conversation. The LLM only sees short ids ("input", "out_1"),
 * never device paths, so it cannot invent a path and tool results can be chained.
 */
class AgentWorkspace {
    private val files = LinkedHashMap<String, WorkspaceFile>()
    private var inputs = 0
    private var outputs = 0
    private var found = 0

    /** A PDF the user picked. [uri] is its content:// string. */
    fun addInput(uri: String, name: String): String {
        inputs++
        val id = if (inputs == 1) "input" else "input_$inputs"
        files[id] = WorkspaceFile(id, uri, name)
        return id
    }

    /** A file a tool produced. */
    fun addOutput(file: File): String {
        outputs++
        val id = "out_$outputs"
        files[id] = WorkspaceFile(id, file.absolutePath, file.name)
        return id
    }

    /** A PDF found on the device by find_pdfs. The same file keeps its id if it is found again. */
    fun addFound(file: File): String {
        files.values.firstOrNull { it.location == file.absolutePath }?.let { return it.id }
        found++
        val id = "pdf_$found"
        files[id] = WorkspaceFile(id, file.absolutePath, file.name)
        return id
    }

    fun get(id: String): WorkspaceFile? = files[id]

    fun all(): List<WorkspaceFile> = files.values.toList()
}

internal fun objectSchema(
    required: List<String>,
    properties: JsonObjectBuilder.() -> Unit
): JsonObject = buildJsonObject {
    put("type", "object")
    put("properties", buildJsonObject(properties))
    put("required", JsonArray(required.map { JsonPrimitive(it) }))
}

internal fun JsonObjectBuilder.prop(
    name: String,
    type: String,
    description: String,
    extra: JsonObjectBuilder.() -> Unit = {}
) {
    put(name, buildJsonObject {
        put("type", type)
        put("description", description)
        extra()
    })
}
