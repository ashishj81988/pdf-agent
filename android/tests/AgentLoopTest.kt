package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AgentLoopTest {

    /** Replays scripted model turns and records what the loop sent back. */
    private class FakeSession(private val replies: List<LlmReply>) : AgentSession {
        val toolResults = ArrayList<List<ToolResult>>()
        private var next = 0
        override suspend fun send(userText: String) = replies[next++]
        override suspend fun sendToolResults(results: List<ToolResult>): LlmReply {
            toolResults.add(results)
            return replies[next++]
        }
    }

    private fun call(name: String) = ToolCall(name, JsonObject(emptyMap()))
    private val ok = ToolOutcome.Success(buildJsonObject { put("file", "out_1") })

    @Test
    fun runsToolsInOrderThenReturnsTheFinalText() = runBlocking {
        val session = FakeSession(
            listOf(
                LlmReply(null, listOf(call("split_pdf"))),
                LlmReply(null, listOf(call("compress_pdf"))),
                LlmReply("Ho gaya.", emptyList())
            )
        )
        val ran = ArrayList<String>()
        val text = runAgentLoop(session, "cmd", execute = { ran.add(it.name); ok }, onEvent = {})
        assertEquals("Ho gaya.", text)
        assertEquals(listOf("split_pdf", "compress_pdf"), ran)
        assertEquals(2, session.toolResults.size)
    }

    @Test
    fun aFailedToolIsReportedToTheModelNotThrown() = runBlocking {
        val session = FakeSession(
            listOf(LlmReply(null, listOf(call("split_pdf"))), LlmReply("Page 9 nahi hai.", emptyList()))
        )
        runAgentLoop(session, "cmd", execute = { ToolOutcome.Failure("The PDF has 8 pages") }, onEvent = {})
        val payload = session.toolResults.single().single().payload
        assertEquals("false", payload["ok"].toString())
        assertTrue(payload["error"].toString().contains("8 pages"))
    }

    @Test
    fun stopsWhenTheModelKeepsCallingTools() = runBlocking {
        val session = FakeSession(List(20) { LlmReply(null, listOf(call("get_pdf_info"))) })
        var ran = 0
        val events = ArrayList<AgentEvent>()
        runAgentLoop(session, "cmd", maxSteps = 3, execute = { ran++; ok }, onEvent = { events.add(it) })
        assertEquals(3, ran)
        assertTrue(events.last() is AgentEvent.Stopped)
    }
}
