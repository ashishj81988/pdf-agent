package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class PdfAgentToolsTest {

    @Test
    fun toolNamesAreUniqueAndSnakeCase() {
        val names = PdfAgentTools.all.map { it.name }
        assertEquals(names.size, names.toSet().size)
        names.forEach { assertTrue(it, Regex("[a-z][a-z0-9_]*").matches(it)) }
    }

    @Test
    fun everySchemaIsAnObjectWhoseRequiredFieldsExist() {
        PdfAgentTools.all.forEach { tool ->
            val schema = tool.parameters
            assertEquals(tool.name, "object", (schema["type"] as JsonPrimitive).content)
            val properties = schema["properties"] as JsonObject
            val required = (schema["required"] as JsonArray).map { (it as JsonPrimitive).content }
            required.forEach { assertTrue("${tool.name}.$it", properties.containsKey(it)) }
            assertTrue(tool.name, tool.description.length > 20)
        }
    }

    @Test
    fun passwordToolsNeverTakeAPasswordArgument() {
        listOf(PdfAgentTools.LOCK_PDF, PdfAgentTools.UNLOCK_PDF).forEach { name ->
            val tool = PdfAgentTools.find(name)
            assertNotNull(name, tool)
            val properties = tool!!.parameters["properties"] as JsonObject
            assertEquals(name, setOf("file"), properties.keys)
        }
    }

    @Test
    fun workspaceGivesStableShortIds() {
        val ws = AgentWorkspace()
        assertEquals("input", ws.addInput("content://a", "a.pdf"))
        assertEquals("input_2", ws.addInput("content://b", "b.pdf"))
        assertEquals("out_1", ws.addOutput(File("/tmp/x.pdf")))
        assertEquals("/tmp/x.pdf", ws.get("out_1")!!.location)
        assertEquals(3, ws.all().size)
    }
}
