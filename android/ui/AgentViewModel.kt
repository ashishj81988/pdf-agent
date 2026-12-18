package com.pdfediter.pdfmanager.pdftool.pdfutils.presentation.viewmodel

import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.AgentEvent
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.AgentSession
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.AgentSettings
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.AgentWorkspace
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.PdfAgent
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.PdfAgentTools
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.ToolOutcome
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.isBusy
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.isRateLimited
import dagger.hilt.android.lifecycle.HiltViewModel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import java.io.File
import javax.inject.Inject

enum class AgentRole { USER, AGENT, STEP, ERROR }

data class AgentMessage(val role: AgentRole, val text: String, val file: File? = null)

data class AgentUiState(
    val pdfName: String? = null,
    val messages: List<AgentMessage> = emptyList(),
    val busy: Boolean = false,
    val passwordPrompt: String? = null,
    /** Location of a PDF the agent asked to open; the screen opens it and calls onOpenHandled. */
    val openRequest: String? = null
)

@HiltViewModel
class AgentViewModel @Inject constructor(
    private val agent: PdfAgent,
    val settings: AgentSettings
) : ViewModel() {

    private val _ui = MutableStateFlow(AgentUiState())
    val ui: StateFlow<AgentUiState> = _ui.asStateFlow()

    private var workspace = AgentWorkspace()
    private var session: AgentSession? = null
    private var pendingPassword: CompletableDeferred<String?>? = null

    /** A new PDF starts a new conversation: old file ids would point at the wrong document. */
    fun onPdfSelected(uri: Uri, name: String) {
        if (_ui.value.busy) return
        workspace = AgentWorkspace().also { it.addInput(uri.toString(), name) }
        session = null
        _ui.value = AgentUiState(pdfName = name)
    }

    fun send(command: String) {
        val text = command.trim()
        if (text.isEmpty() || _ui.value.busy) return
        add(AgentRole.USER, text)
        _ui.update { it.copy(busy = true) }
        viewModelScope.launch {
            try {
                val s = session ?: agent.newSession().also { session = it }
                agent.run(s, text, workspace, askPassword = { askPassword(it) }) { event -> show(event) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // A failed request can leave the chat history half written; start clean next time.
                session = null
                android.util.Log.w("PdfAgent", "Agent request failed", e)
                add(
                    AgentRole.ERROR,
                    if (e.isRateLimited()) "Request limit reached. Wait one minute, then send again."
                    else if (e.isBusy()) "The AI service is busy right now. Wait a minute and send again."
                    else if (settings.useServer) e.message ?: "The agent server request failed."
                    else "Could not reach the AI service. Check your internet and try again. (${e.message})"
                )
            } finally {
                _ui.update { it.copy(busy = false, passwordPrompt = null) }
            }
        }
    }

    /** The backend is chosen when a conversation starts, so a change starts a new one. */
    fun onBackendChanged() {
        if (_ui.value.busy) return
        session = null
        add(AgentRole.STEP, if (settings.useServer) "Brain: server at ${settings.serverUrl}" else "Brain: Gemini direct")
    }

    fun onOpenHandled() = _ui.update { it.copy(openRequest = null) }

    /** null means the user cancelled the dialog. */
    fun onPassword(value: String?) {
        _ui.update { it.copy(passwordPrompt = null) }
        pendingPassword?.complete(value)
        pendingPassword = null
    }

    private suspend fun askPassword(reason: String): String? {
        val deferred = CompletableDeferred<String?>()
        pendingPassword = deferred
        _ui.update { it.copy(passwordPrompt = reason) }
        return deferred.await()
    }

    private fun show(event: AgentEvent) {
        when (event) {
            // Shown before the tool runs, so a slow or stuck step is visible by name.
            is AgentEvent.ToolStarted -> add(AgentRole.STEP, "${LABELS[event.call.name] ?: event.call.name}: started")
            is AgentEvent.ToolFinished -> {
                val label = LABELS[event.call.name] ?: event.call.name
                when (val outcome = event.outcome) {
                    is ToolOutcome.Success -> when (event.call.name) {
                        PdfAgentTools.FIND_PDFS -> add(AgentRole.STEP, "$label: ${outcome.data.text("matched") ?: "0"} matched")
                        PdfAgentTools.SEARCH_IN_PDFS -> showSearchMatches(label, outcome.data)
                        PdfAgentTools.OPEN_PDF -> {
                            val location = outcome.data.text("file")?.let { workspace.get(it)?.location }
                            add(AgentRole.STEP, "$label: ${outcome.data.text("name").orEmpty()}", outputFile(outcome))
                            if (location != null) _ui.update { it.copy(openRequest = location) }
                        }
                        else -> add(AgentRole.STEP, "$label: done", outputFile(outcome))
                    }
                    is ToolOutcome.Failure -> add(AgentRole.STEP, "$label: ${outcome.message}")
                }
            }
            is AgentEvent.Final -> add(AgentRole.AGENT, event.text)
            is AgentEvent.Stopped -> add(AgentRole.ERROR, event.reason)
        }
    }

    /** One row per PDF that contains the text, each with an Open button. */
    private fun showSearchMatches(label: String, data: JsonObject) {
        val results = (data["results"] as? JsonArray).orEmpty().mapNotNull { it as? JsonObject }
        val hits = results.filter { it.text("status") == "found" }
        add(AgentRole.STEP, "$label: found in ${hits.size} of ${results.size}")
        for (hit in hits) {
            val id = hit.text("file") ?: continue
            val location = workspace.get(id)?.location ?: continue
            val pages = (hit["pages"] as? JsonArray).orEmpty().joinToString { (it as? JsonPrimitive)?.contentOrNull.orEmpty() }
            add(
                AgentRole.STEP,
                "${hit.text("name") ?: id}: page $pages",
                if (location.startsWith("content://")) null else File(location)
            )
        }
    }

    private fun JsonObject.text(key: String): String? = (this[key] as? JsonPrimitive)?.contentOrNull

    /** The file a step produced, so the row can show an Open button. */
    private fun outputFile(outcome: ToolOutcome.Success): File? {
        val id = (outcome.data["file"] as? JsonPrimitive)?.contentOrNull
            ?: ((outcome.data["files"] as? JsonArray)?.firstOrNull() as? JsonPrimitive)?.contentOrNull
            ?: return null
        val location = workspace.get(id)?.location ?: return null
        return if (location.startsWith("content://")) null else File(location)
    }

    private fun add(role: AgentRole, text: String, file: File? = null) {
        _ui.update { it.copy(messages = it.messages + AgentMessage(role, text, file)) }
    }

    override fun onCleared() {
        pendingPassword?.complete(null)
    }

    private companion object {
        val LABELS = mapOf(
            PdfAgentTools.GET_PDF_INFO to "Read PDF",
            PdfAgentTools.SPLIT_PDF to "Extract pages",
            PdfAgentTools.MERGE_PDFS to "Merge",
            PdfAgentTools.COMPRESS_PDF to "Compress",
            PdfAgentTools.ADD_WATERMARK to "Watermark",
            PdfAgentTools.LOCK_PDF to "Lock",
            PdfAgentTools.UNLOCK_PDF to "Unlock",
            PdfAgentTools.PDF_TO_IMAGES to "Save as images",
            PdfAgentTools.FIND_PDFS to "Find PDFs on phone",
            PdfAgentTools.SEARCH_IN_PDFS to "Search inside PDFs",
            PdfAgentTools.OPEN_PDF to "Open"
        )
    }
}
