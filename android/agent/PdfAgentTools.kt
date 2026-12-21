package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

/**
 * The tool list of the PDF Agent (roadmap Phase 0).
 *
 * Descriptions are written for the model, not for people: they say when to use
 * the tool, what it returns and which tool to try when it fails. Tuning these
 * texts is most of the Phase 2 eval work.
 *
 * find_pdfs and search_in_pdfs need "All files access", which only the debug build requests.
 *
 * Not exposed on purpose: Sign PDF (needs the user to draw and place a signature)
 * and Images to PDF (needs the image picker).
 */
object PdfAgentTools {

    const val GET_PDF_INFO = "get_pdf_info"
    const val SPLIT_PDF = "split_pdf"
    const val MERGE_PDFS = "merge_pdfs"
    const val COMPRESS_PDF = "compress_pdf"
    const val ADD_WATERMARK = "add_watermark"
    const val LOCK_PDF = "lock_pdf"
    const val UNLOCK_PDF = "unlock_pdf"
    const val PDF_TO_IMAGES = "pdf_to_images"
    const val FIND_PDFS = "find_pdfs"
    const val SEARCH_IN_PDFS = "search_in_pdfs"
    const val OPEN_PDF = "open_pdf"

    private const val FILE_DESC =
        "File id from the workspace: 'input' for the user's PDF, or an id such as 'out_1' returned by an earlier tool."

    val all: List<ToolSpec> = listOf(
        ToolSpec(
            GET_PDF_INFO,
            "Get the page count and name of a PDF. Call this before split_pdf when the user " +
                "refers to pages relative to the end (\"last 2 pages\", \"second half\").",
            objectSchema(listOf("file")) { prop("file", "string", FILE_DESC) }
        ),
        ToolSpec(
            SPLIT_PDF,
            "Extract page ranges from a PDF. Each range becomes one new PDF. To extract pages 3 to 7 " +
                "as one file, pass a single range {from:3,to:7}. Pages are 1-based and inclusive. " +
                "Returns the ids of the new files.",
            objectSchema(listOf("file", "ranges")) {
                prop("file", "string", FILE_DESC)
                prop("ranges", "array", "Page ranges to extract, in output order.") {
                    put("minItems", 1)
                    put("items", objectSchema(listOf("from", "to")) {
                        prop("from", "integer", "First page, 1-based.") { put("minimum", 1) }
                        prop("to", "integer", "Last page, inclusive. Same as 'from' for a single page.") { put("minimum", 1) }
                    })
                }
            }
        ),
        ToolSpec(
            MERGE_PDFS,
            "Join two or more PDFs into one, in the order given. Returns the id of the merged file.",
            objectSchema(listOf("files")) {
                prop("files", "array", "File ids in the order their pages should appear.") {
                    put("minItems", 2)
                    put("items", buildJsonObject { put("type", "string") })
                }
            }
        ),
        ToolSpec(
            COMPRESS_PDF,
            "Make a PDF smaller by recompressing its images. Returns the new file id with the old and " +
                "new size in bytes. Fails if the PDF is already optimized or is password protected " +
                "(use unlock_pdf first).",
            objectSchema(listOf("file")) {
                prop("file", "string", FILE_DESC)
                prop(
                    "level", "string",
                    "low = best quality, small saving; recommended = default; extreme = smallest file, visible quality loss. " +
                        "Use recommended unless the user asks for quality or for the smallest size."
                ) {
                    put("enum", JsonArray(listOf("low", "recommended", "extreme").map { JsonPrimitive(it) }))
                }
            }
        ),
        ToolSpec(
            ADD_WATERMARK,
            "Stamp a text watermark on a PDF: on every page, or only on the pages listed in 'pages'. " +
                "The result is always the whole document with all its pages; with 'pages' the other " +
                "pages are kept unchanged. To get only some pages as a watermarked file, use split_pdf " +
                "first and watermark its result. Returns the id of the watermarked file.",
            objectSchema(listOf("file", "text")) {
                prop("file", "string", FILE_DESC)
                prop("text", "string", "Watermark text, e.g. CONFIDENTIAL.")
                prop("pages", "array", "Pages to stamp, 1-based. Leave out to stamp every page.") {
                    put("items", objectSchema(listOf("from", "to")) {
                        prop("from", "integer", "First page, 1-based.") { put("minimum", 1) }
                        prop("to", "integer", "Last page, inclusive. Same as 'from' for a single page.") { put("minimum", 1) }
                    })
                }
                prop("font_size", "number", "Text size in points. Default 50.")
                prop("opacity", "number", "0.0 (invisible) to 1.0 (solid). Default 0.5.") {
                    put("minimum", 0); put("maximum", 1)
                }
                prop("rotation", "number", "Angle in degrees. Default -45 (diagonal). Use 0 for horizontal.")
            }
        ),
        ToolSpec(
            LOCK_PDF,
            "Protect a PDF with a password. The app asks the user for the password itself, so never " +
                "ask for it in chat and never pass one. Returns the id of the locked file.",
            objectSchema(listOf("file")) { prop("file", "string", FILE_DESC) }
        ),
        ToolSpec(
            UNLOCK_PDF,
            "Remove the password from a PDF. The app asks the user for the current password itself, " +
                "so never ask for it in chat. Use this when another tool reports that the PDF is " +
                "password protected. Returns the id of the unlocked file.",
            objectSchema(listOf("file")) { prop("file", "string", FILE_DESC) }
        ),
        ToolSpec(
            PDF_TO_IMAGES,
            "Save every page of a PDF as a JPEG image in the phone gallery. Returns how many images " +
                "were saved and where. The images are not workspace files and cannot be passed to other tools.",
            objectSchema(listOf("file")) { prop("file", "string", FILE_DESC) }
        ),
        ToolSpec(
            FIND_PDFS,
            "Find PDF files on the phone's storage by file name. Returns up to 'limit' files in the " +
                "order set by 'sort', each with its size and a workspace id (pdf_1, pdf_2, ...) that " +
                "other tools accept. For the biggest or smallest PDF, use sort with limit 1. It only " +
                "looks at file names: to check what is written inside the files, pass the returned ids " +
                "to search_in_pdfs. Give several spellings and related words in 'query' because file " +
                "names are messy (for insurance: \"insurance policy bima lic premium\"). Leave 'query' " +
                "empty to list all PDFs when the user describes the content and not the name.",
            objectSchema(emptyList()) {
                prop("query", "string", "Words separated by spaces. A file matches if its name contains any one of them. Empty matches every PDF.")
                prop("limit", "integer", "Maximum files to return, 1 to 50. Default 20.")
                prop("sort", "string", "newest = most recently changed first (default); largest = biggest file first; smallest = smallest first.") {
                    put("enum", JsonArray(listOf("newest", "largest", "smallest").map { JsonPrimitive(it) }))
                }
            }
        ),
        ToolSpec(
            SEARCH_IN_PDFS,
            "Check whether a word or phrase is written inside PDFs. Runs on the phone; the document " +
                "text is not sent anywhere. Pass many file ids in one call rather than one call per " +
                "file. For each file returns status: found (with page numbers and match count), " +
                "not_found, no_text (a scanned PDF with no selectable text, so it could not be " +
                "checked), locked (password protected), not_searched (time ran out, call again with " +
                "those ids) or error. The match ignores upper and lower case. Search one short phrase " +
                "per call; for alternatives (\"android developer\" or \"android engineer\") call once per phrase.",
            objectSchema(listOf("files", "text")) {
                prop("files", "array", "Workspace file ids to search, at most 40.") {
                    put("minItems", 1)
                    put("items", buildJsonObject { put("type", "string") })
                }
                prop("text", "string", "The word or phrase to look for, for example: android developer")
            }
        ),
        ToolSpec(
            OPEN_PDF,
            "Open one PDF in the phone's PDF viewer so the user can read it. Call it only when the " +
                "user's own words ask to open, show or view a file; never open a file just because " +
                "you created or found it. Without this call nothing opens. One file per call. If " +
                "several files fit and the user did not say which, open the best match and name the " +
                "others in your reply.",
            objectSchema(listOf("file")) { prop("file", "string", FILE_DESC) }
        )
    )

    fun find(name: String): ToolSpec? = all.firstOrNull { it.name == name }
}
