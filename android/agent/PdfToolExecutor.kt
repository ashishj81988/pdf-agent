package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import com.pdfediter.pdfmanager.pdftool.pdfutils.data.datasource.CompressLevel
import com.pdfediter.pdfmanager.pdftool.pdfutils.data.datasource.PdfFileDataSource
import com.pdfediter.pdfmanager.pdftool.pdfutils.data.datasource.PdfToolsDataSource
import com.pdfediter.pdfmanager.pdftool.pdfutils.domain.model.Result
import com.pdfediter.pdfmanager.pdftool.pdfutils.domain.model.WatermarkParams
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.pdmodel.encryption.InvalidPasswordException
import com.tom_roush.pdfbox.text.PDFTextStripper
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.floatOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.put
import java.io.File
import java.io.IOException
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Runs a tool call from the LLM against the existing PDF code. It only adapts
 * arguments and results; all PDF work stays in the data sources.
 *
 * Every problem comes back as [ToolOutcome.Failure] with a message the model can
 * act on (wrong page number, unknown file id), so the agent loop can retry
 * instead of crashing.
 */
@Singleton
class PdfToolExecutor @Inject constructor(
    @ApplicationContext private val context: Context,
    private val fileSource: PdfFileDataSource,
    private val toolsSource: PdfToolsDataSource
) {

    suspend fun execute(
        name: String,
        args: JsonObject,
        workspace: AgentWorkspace,
        askPassword: PasswordProvider
    ): ToolOutcome = try {
        when (name) {
            PdfAgentTools.GET_PDF_INFO -> info(args, workspace)
            PdfAgentTools.SPLIT_PDF -> split(args, workspace)
            PdfAgentTools.MERGE_PDFS -> merge(args, workspace)
            PdfAgentTools.COMPRESS_PDF -> compress(args, workspace)
            PdfAgentTools.ADD_WATERMARK -> watermark(args, workspace)
            PdfAgentTools.LOCK_PDF -> lock(args, workspace, askPassword)
            PdfAgentTools.UNLOCK_PDF -> unlock(args, workspace, askPassword)
            PdfAgentTools.PDF_TO_IMAGES -> toImages(args, workspace)
            PdfAgentTools.FIND_PDFS -> findPdfs(args, workspace)
            PdfAgentTools.SEARCH_IN_PDFS -> searchInPdfs(args, workspace)
            // The screen does the opening when it sees this result; here only the id is checked.
            PdfAgentTools.OPEN_PDF -> file(args, workspace).let { f ->
                ToolOutcome.Success(buildJsonObject { put("file", f.id); put("name", f.name); put("sent_to_viewer", true) })
            }
            else -> ToolOutcome.Failure(
                "Unknown tool '$name'. Available tools: ${PdfAgentTools.all.joinToString { it.name }}"
            )
        }
    } catch (e: CancellationException) {
        throw e
    } catch (e: BadArgs) {
        ToolOutcome.Failure(e.message ?: "Invalid arguments")
    } catch (e: Exception) {
        ToolOutcome.Failure("Tool '$name' failed: ${e.message}")
    }

    // ------------------------------------------------------------------ tools

    private suspend fun info(args: JsonObject, ws: AgentWorkspace): ToolOutcome {
        val f = file(args, ws)
        return fileSource.getPageCount(f.location).toOutcome { pages ->
            buildJsonObject {
                put("file", f.id)
                put("name", f.name)
                put("pages", pages)
            }
        }
    }

    private suspend fun split(args: JsonObject, ws: AgentWorkspace): ToolOutcome {
        val f = file(args, ws)
        val raw = args["ranges"] as? JsonArray ?: throw BadArgs("'ranges' must be an array of {from,to}.")
        if (raw.isEmpty()) throw BadArgs("'ranges' needs at least one {from,to}.")
        val total = when (val count = fileSource.getPageCount(f.location)) {
            is Result.Success -> count.data
            is Result.Error -> return ToolOutcome.Failure(count.message)
            Result.Loading -> return ToolOutcome.Failure("Could not read the PDF.")
        }
        val ranges = pageRanges(raw, total)
        val base = f.name.substringBeforeLast('.').take(40).ifBlank { "document" }
        return fileSource.splitPdf(f.location, ranges, fileSource.getSplitOutputDirectory().absolutePath, base)
            .toOutcome { files ->
                buildJsonObject {
                    put("files", JsonArray(files.map { JsonPrimitive(ws.addOutput(it)) }))
                    put("source_pages", total)
                }
            }
    }

    private suspend fun merge(args: JsonObject, ws: AgentWorkspace): ToolOutcome {
        val ids = (args["files"] as? JsonArray)?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
            ?: throw BadArgs("'files' must be an array of file ids.")
        if (ids.size < 2) throw BadArgs("merge_pdfs needs at least two file ids.")
        val inputs = ids.map { ws.get(it) ?: throw unknownFile(it, ws) }

        // The existing code merges two files at a time, so fold left over the list.
        var current = inputs.first().location
        var last: File? = null
        for (i in 1 until inputs.size) {
            // Distinct prefix per step: two steps in the same second must not share a name.
            val out = File(fileSource.getMergedOutputDirectory(), fileSource.generateOutputFileName("merged_$i"))
            when (val r = fileSource.mergePdfs(current, inputs[i].location, out.absolutePath)) {
                is Result.Success -> {
                    last = r.data
                    current = r.data.absolutePath
                }
                is Result.Error -> return ToolOutcome.Failure(r.message)
                Result.Loading -> return ToolOutcome.Failure("Merge did not finish.")
            }
        }
        val merged = last ?: return ToolOutcome.Failure("Merge did not produce a file.")
        return ToolOutcome.Success(buildJsonObject { put("file", ws.addOutput(merged)) })
    }

    private suspend fun compress(args: JsonObject, ws: AgentWorkspace): ToolOutcome {
        val f = file(args, ws)
        val level = when (val l = args.str("level")?.lowercase()) {
            null, "recommended" -> CompressLevel.RECOMMENDED
            "low" -> CompressLevel.LOW
            "extreme" -> CompressLevel.EXTREME
            else -> throw BadArgs("'level' must be low, recommended or extreme, not '$l'.")
        }
        return toolsSource.compress(f.toUri(), f.name, level).toOutcome { out ->
            buildJsonObject {
                put("file", ws.addOutput(out.file))
                put("original_bytes", out.originalSize)
                put("new_bytes", out.newSize)
            }
        }
    }

    /** Reads [{from,to}, ...] and checks every range against the document's length. */
    private fun pageRanges(raw: JsonArray, total: Int): List<IntRange> = raw.map { item ->
        val obj = item as? JsonObject ?: throw BadArgs("Each range must be an object {from,to}.")
        val from = obj.int("from") ?: throw BadArgs("A range is missing 'from'.")
        val to = obj.int("to") ?: from
        if (from < 1 || to > total || from > to) {
            throw BadArgs("Range $from-$to is not valid. The PDF has $total pages (1 to $total).")
        }
        from..to
    }

    private suspend fun watermark(args: JsonObject, ws: AgentWorkspace): ToolOutcome {
        val f = file(args, ws)
        val text = args.str("text")?.trim().orEmpty()
        if (text.isEmpty()) throw BadArgs("'text' is required and cannot be empty.")
        val defaults = WatermarkParams(text)
        val params = defaults.copy(
            fontSize = args.float("font_size") ?: defaults.fontSize,
            opacity = (args.float("opacity") ?: defaults.opacity).coerceIn(0f, 1f),
            rotation = args.float("rotation") ?: defaults.rotation
        )
        // 'pages' limits where the stamp goes. The output is still the whole document.
        val wanted = (args["pages"] as? JsonArray)?.takeIf { it.isNotEmpty() }
        val total = when (val count = fileSource.getPageCount(f.location)) {
            is Result.Success -> count.data
            is Result.Error -> return ToolOutcome.Failure(count.message)
            Result.Loading -> return ToolOutcome.Failure("Could not read the PDF.")
        }
        val pages = wanted?.let { raw -> pageRanges(raw, total).flatMap { it.toList() }.toSortedSet() }
        val out = File(fileSource.getOutputDirectory(), fileSource.generateOutputFileName("watermarked"))
        return fileSource.addWatermarkToPdf(f.location, params, out.absolutePath, pages)
            .toOutcome {
                buildJsonObject {
                    put("file", ws.addOutput(it))
                    put("pages_in_file", total)
                    put("pages_stamped", JsonArray((pages ?: (1..total).toSortedSet()).map { n -> JsonPrimitive(n) }))
                }
            }
    }

    private suspend fun lock(args: JsonObject, ws: AgentWorkspace, askPassword: PasswordProvider): ToolOutcome {
        val f = file(args, ws)
        val password = askPassword("Set a password for ${f.name}")
        if (password.isNullOrEmpty()) return ToolOutcome.Failure("The user cancelled the password prompt. Do not retry.")
        val out = File(fileSource.getLockedOutputDirectory(), fileSource.generateOutputFileName("locked"))
        return fileSource.addPasswordToPdf(f.location, password, out.absolutePath)
            .toOutcome { buildJsonObject { put("file", ws.addOutput(it)) } }
    }

    private suspend fun unlock(args: JsonObject, ws: AgentWorkspace, askPassword: PasswordProvider): ToolOutcome {
        val f = file(args, ws)
        val password = askPassword("Enter the password of ${f.name}")
            ?: return ToolOutcome.Failure("The user cancelled the password prompt. Do not retry.")
        return toolsSource.unlock(f.toUri(), f.name, password)
            .toOutcome { buildJsonObject { put("file", ws.addOutput(it)) } }
    }

    private suspend fun toImages(args: JsonObject, ws: AgentWorkspace): ToolOutcome {
        val f = file(args, ws)
        return toolsSource.pdfToImages(f.toUri(), f.name) { _, _ -> }.toOutcome { out ->
            buildJsonObject {
                put("images_saved", out.uris.size)
                put("location", out.location)
            }
        }
    }

    // ------------------------------------------------------- find and search

    private suspend fun findPdfs(args: JsonObject, ws: AgentWorkspace): ToolOutcome = withContext(Dispatchers.IO) {
        if (!canSearchStorage()) {
            return@withContext ToolOutcome.Failure(
                "The app is not allowed to search the phone's files yet. Tell the user to tap " +
                    "'Allow file search' at the top of this screen and then send the command again. Do not retry now."
            )
        }
        val words = args.str("query").orEmpty().lowercase().split(Regex("[\\s,]+")).filter { it.length >= 2 }
        val limit = (args.int("limit") ?: 20).coerceIn(1, 50)
        val sort = args.str("sort")?.lowercase() ?: "newest"
        if (sort !in setOf("newest", "largest", "smallest")) throw BadArgs("'sort' must be newest, largest or smallest.")
        val root = Environment.getExternalStorageDirectory()
        val matched = ArrayList<File>()
        var total = 0
        val pending = ArrayDeque<File>().apply { add(root) }
        while (pending.isNotEmpty()) {
            val dir = pending.removeLast()
            val children = dir.listFiles() ?: continue
            for (child in children) {
                if (child.isDirectory) {
                    // Hidden folders and Android/ (other apps' private data) are noise, not the user's documents.
                    val skip = child.name.startsWith(".") || (dir == root && child.name == "Android")
                    if (!skip) pending.add(child)
                } else if (child.name.endsWith(".pdf", ignoreCase = true)) {
                    total++
                    val name = child.name.lowercase()
                    if (words.isEmpty() || words.any { name.contains(it) }) matched.add(child)
                }
            }
        }
        // Sorted before the limit is applied, so "the largest PDF" is the largest on the phone
        // and not just the largest of the newest twenty.
        when (sort) {
            "largest" -> matched.sortByDescending { it.length() }
            "smallest" -> matched.sortBy { it.length() }
            else -> matched.sortByDescending { it.lastModified() }
        }
        ToolOutcome.Success(buildJsonObject {
            put("pdfs_on_device", total)
            put("matched", matched.size)
            put("returned", minOf(matched.size, limit))
            put("sorted_by", sort)
            put("files", JsonArray(matched.take(limit).map { file ->
                buildJsonObject {
                    put("file", ws.addFound(file))
                    put("name", file.name)
                    put("folder", file.parentFile?.absolutePath.orEmpty().removePrefix(root.absolutePath).ifEmpty { "/" })
                    put("size_kb", file.length() / 1024)
                }
            }))
        })
    }

    private suspend fun searchInPdfs(args: JsonObject, ws: AgentWorkspace): ToolOutcome = withContext(Dispatchers.IO) {
        val phrase = normalize(args.str("text").orEmpty())
        if (phrase.length < 2) throw BadArgs("'text' must be at least 2 characters.")
        val ids = (args["files"] as? JsonArray)?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
            ?: throw BadArgs("'files' must be an array of file ids.")
        if (ids.isEmpty()) throw BadArgs("'files' needs at least one file id.")
        if (ids.size > MAX_SEARCH_FILES) throw BadArgs("At most $MAX_SEARCH_FILES files per call. Split the list.")

        // One call may cover many files; stop before the model request times out and say what is left.
        val deadline = System.currentTimeMillis() + SEARCH_BUDGET_MS
        var found = 0
        val results = ids.map { id ->
            val file = ws.get(id)
            when {
                file == null -> result(id, null, "error", "unknown file id")
                System.currentTimeMillis() > deadline -> result(id, file.name, "not_searched")
                else -> searchOne(file, phrase).also { if (it["status"] == JsonPrimitive("found")) found++ }
            }
        }
        ToolOutcome.Success(buildJsonObject {
            put("searched_for", phrase)
            put("files_with_match", found)
            put("results", JsonArray(results))
        })
    }

    /** Only page numbers and counts leave this function, never the document's text. */
    private fun searchOne(file: WorkspaceFile, phrase: String): JsonObject {
        if (!file.location.startsWith("content://") && File(file.location).length() > MAX_SEARCH_BYTES) {
            return result(file.id, file.name, "error", "file is larger than ${MAX_SEARCH_BYTES / (1024 * 1024)} MB")
        }
        return try {
            open(file).use { doc ->
                val pages = minOf(doc.numberOfPages, MAX_SEARCH_PAGES)
                val stripper = PDFTextStripper()
                val hits = ArrayList<Int>()
                var matches = 0
                var characters = 0
                for (page in 1..pages) {
                    stripper.startPage = page
                    stripper.endPage = page
                    val text = normalize(stripper.getText(doc))
                    characters += text.length
                    var from = text.indexOf(phrase)
                    if (from >= 0) hits.add(page)
                    while (from >= 0) {
                        matches++
                        from = text.indexOf(phrase, from + phrase.length)
                    }
                }
                buildJsonObject {
                    put("file", file.id)
                    put("name", file.name)
                    // Almost no text on any page means a scan: "not found" would be a wrong answer.
                    put("status", if (hits.isNotEmpty()) "found" else if (characters < 20 * pages) "no_text" else "not_found")
                    if (hits.isNotEmpty()) {
                        put("pages", JsonArray(hits.map { JsonPrimitive(it) }))
                        put("matches", matches)
                    }
                    put("pages_searched", pages)
                    if (doc.numberOfPages > pages) put("pages_total", doc.numberOfPages)
                }
            }
        } catch (e: InvalidPasswordException) {
            result(file.id, file.name, "locked")
        } catch (e: OutOfMemoryError) {
            result(file.id, file.name, "error", "too large to read on this phone")
        } catch (e: Exception) {
            result(file.id, file.name, "error", e.message ?: "could not read the file")
        }
    }

    private fun result(id: String, name: String?, status: String, detail: String? = null) = buildJsonObject {
        put("file", id)
        if (name != null) put("name", name)
        put("status", status)
        if (detail != null) put("detail", detail)
    }

    private fun open(file: WorkspaceFile): PDDocument =
        if (file.location.startsWith("content://")) {
            context.contentResolver.openInputStream(Uri.parse(file.location))?.use { PDDocument.load(it) }
                ?: throw IOException("could not open the file")
        } else {
            PDDocument.load(File(file.location))
        }

    /** PDF text breaks lines mid-phrase, so compare with all whitespace collapsed and lower case. */
    private fun normalize(text: String): String = text.lowercase().replace(Regex("\\s+"), " ").trim()

    // ---------------------------------------------------------------- helpers

    private class BadArgs(message: String) : Exception(message)

    companion object {
        private const val MAX_SEARCH_FILES = 40
        private const val MAX_SEARCH_PAGES = 60
        private const val MAX_SEARCH_BYTES = 30L * 1024 * 1024
        private const val SEARCH_BUDGET_MS = 30_000L

        /** "All files access" (Android 11+). Without it only this app's own folders are readable. */
        fun canSearchStorage(): Boolean =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && Environment.isExternalStorageManager()
    }

    private fun file(args: JsonObject, ws: AgentWorkspace): WorkspaceFile {
        val id = args.str("file") ?: throw BadArgs("'file' is required.")
        return ws.get(id) ?: throw unknownFile(id, ws)
    }

    private fun unknownFile(id: String, ws: AgentWorkspace) =
        BadArgs("No file with id '$id'. Available ids: ${ws.all().joinToString { it.id }.ifEmpty { "none" }}")

    /** Uri.fromFile encodes spaces and # in output names; a hand-built file:// string would not. */
    private fun WorkspaceFile.toUri(): Uri =
        if (location.startsWith("content://")) Uri.parse(location) else Uri.fromFile(File(location))

    private fun JsonObject.str(key: String): String? = (this[key] as? JsonPrimitive)?.contentOrNull
    private fun JsonObject.int(key: String): Int? = (this[key] as? JsonPrimitive)?.intOrNull
    private fun JsonObject.float(key: String): Float? = (this[key] as? JsonPrimitive)?.floatOrNull

    private inline fun <T> Result<T>.toOutcome(onSuccess: (T) -> JsonObject): ToolOutcome = when (this) {
        is Result.Success -> ToolOutcome.Success(onSuccess(data))
        is Result.Error -> ToolOutcome.Failure(message)
        Result.Loading -> ToolOutcome.Failure("The operation did not finish.")
    }
}
