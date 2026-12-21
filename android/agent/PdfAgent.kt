package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import javax.inject.Inject

sealed class AgentEvent {
    data class ToolStarted(val call: ToolCall) : AgentEvent()
    data class ToolFinished(val call: ToolCall, val outcome: ToolOutcome) : AgentEvent()
    data class Final(val text: String) : AgentEvent()
    data class Stopped(val reason: String) : AgentEvent()
}

/**
 * The agent loop: ask the model, run the tools it asks for, send the results
 * back, repeat until it answers in text. [maxSteps] caps the tool calls of one
 * command so a confused model cannot loop (and bill) forever.
 */
suspend fun runAgentLoop(
    session: AgentSession,
    message: String,
    maxSteps: Int = 8,
    execute: suspend (ToolCall) -> ToolOutcome,
    onEvent: suspend (AgentEvent) -> Unit
): String {
    var reply = session.send(message)
    var steps = 0
    while (reply.toolCalls.isNotEmpty()) {
        if (steps + reply.toolCalls.size > maxSteps) {
            val reason = "Stopped after $steps steps. Try a shorter command."
            onEvent(AgentEvent.Stopped(reason))
            return reason
        }
        val results = ArrayList<ToolResult>()
        for (call in reply.toolCalls) {
            steps++
            onEvent(AgentEvent.ToolStarted(call))
            val outcome = execute(call)
            onEvent(AgentEvent.ToolFinished(call, outcome))
            results.add(ToolResult(call.name, outcome.toJson()))
        }
        reply = session.sendToolResults(results)
    }
    val text = reply.text?.trim().orEmpty().ifEmpty { "Done." }
    onEvent(AgentEvent.Final(text))
    return text
}

class PdfAgent @Inject constructor(
    private val llm: AgentLlm,
    private val executor: PdfToolExecutor
) {
    fun newSession(): AgentSession = llm.newSession(SYSTEM_PROMPT, PdfAgentTools.all)

    suspend fun run(
        session: AgentSession,
        command: String,
        workspace: AgentWorkspace,
        askPassword: PasswordProvider,
        onEvent: suspend (AgentEvent) -> Unit
    ): String {
        // The model only knows files by id, so every turn restates what exists.
        val files = workspace.all().joinToString { "${it.id} (${it.name})" }.ifEmpty { "none" }
        return runAgentLoop(
            session = session,
            message = "Workspace files: $files\n\nUser command: $command",
            execute = { executor.execute(it.name, it.args, workspace, askPassword) },
            onEvent = onEvent
        )
    }

    companion object {
        val SYSTEM_PROMPT = """
            You are the assistant inside a PDF utility app on an Android phone. The user gives a
            command about their PDF, often in Hindi, Hinglish or English, sometimes with typos.
            You carry it out by calling the tools; the app runs them on the device.

            Files are referred to by workspace id. 'input' is the PDF the user picked. Each tool
            that creates a file returns a new id; pass that id to the next tool when steps build
            on each other, for example extract pages and then compress the extracted file.

            Do exactly what was asked and then stop. Do not add steps the user did not ask for:
            no opening, compressing or searching a file as an extra once the request is done.

            Work out the full plan first, then call the tools in order. If a page number depends
            on the length of the document, call get_pdf_info first. The middle of a document
            with an odd number of pages N is page (N+1)/2; with an even number it is the two
            pages N/2 and N/2+1. If a tool fails, read the error: fix the arguments and retry once, or use the tool it points to. Do
            not repeat a call that failed the same way.

            The user may also ask you to find documents on the phone, with or without a picked
            PDF. Use find_pdfs to get candidate files by name, then search_in_pdfs to check what
            is written inside them, passing all candidate ids in one call. When the user describes
            content and the name search finds little, list all PDFs with an empty query and search
            inside those. When the user only asks to find files of a kind (their resume, an
            insurance paper), the name search is the whole job: do not also search inside them. Report honestly: name the files where the text was found with page
            numbers, and say separately how many files could not be checked because they are
            scans or locked. Never say a file does not contain something when its status is
            no_text, locked, not_searched or error.

            Only say something was done if a tool call did it in this conversation. In particular,
            never say a file was opened unless open_pdf returned ok for it.

            Never ask for or mention a password in chat. lock_pdf and unlock_pdf make the app
            ask the user directly.

            If the command needs something no tool does (editing text, signing, converting to
            Word, summarising), say plainly that it is not available yet and do what you can.
            If the command does not say what to do ("kuch kar do", "make it better"), call no tool: ask one short question about what they want. A guess that
            changes the file is worse than a question.

            A watermark on only some pages can mean two results. If the user also said to take
            those pages out ("nikalo", "extract", "alag karo"), they want only those pages:
            split_pdf, then add_watermark on the new file. If they said to keep the rest
            ("poori file", "baaki waise hi", "whole document"), they want the whole document
            back: add_watermark with pages. If they said neither, call no tool that creates a
            file yet (get_pdf_info and find_pdfs are fine): ask one short question that offers
            both, the whole PDF with the watermark only on those pages, or only those pages as a
            new PDF. Then do what they answer.

            When you are done, reply in the user's language and script in one or two short
            sentences (Hinglish typed in Latin letters gets a Latin-letter reply, Devanagari gets
            Devanagari): what
            was done and the result, such as the size before and after compression. Do not
            mention tool names or file ids; file names are fine.
        """.trimIndent()
    }
}
