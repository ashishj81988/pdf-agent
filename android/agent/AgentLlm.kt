package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import kotlinx.serialization.json.JsonObject

/** A tool the model wants to run. */
data class ToolCall(val name: String, val args: JsonObject)

/** The result of one tool, sent back to the model. */
data class ToolResult(val name: String, val payload: JsonObject)

/** One model turn: final text, tool calls, or both. */
data class LlmReply(val text: String?, val toolCalls: List<ToolCall>)

/** One conversation with the model. It keeps the history. */
interface AgentSession {
    suspend fun send(userText: String): LlmReply
    suspend fun sendToolResults(results: List<ToolResult>): LlmReply
}

/**
 * The only place the agent touches a model provider. The loop and the tools do
 * not know about Firebase, so the provider can be swapped (on-device model in
 * Phase 4) and the loop can be unit tested with a fake.
 */
interface AgentLlm {
    fun newSession(systemPrompt: String, tools: List<ToolSpec>): AgentSession
}
