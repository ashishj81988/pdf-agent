# PDF Agent: Phase 0 (tool list)

Goal: the user types a command ("page 3 se 7 nikalo aur compress karo"), an LLM
picks tools from this list, and the app runs them with the existing PDF code.

## Files

| File | What it is |
|---|---|
| `agent/AgentTool.kt` | `ToolSpec`, `ToolOutcome`, `AgentWorkspace` (file ids) |
| `agent/PdfAgentTools.kt` | The 8 tool definitions: name, description, JSON Schema |
| `agent/PdfToolExecutor.kt` | Runs a tool call against `PdfFileDataSource` / `PdfToolsDataSource` |
| `test/.../agent/PdfAgentToolsTest.kt` | Checks the schemas and the workspace ids |

Nothing existing was changed. The agent package is not wired into any screen yet.

## Tools

| Tool | Arguments | Runs |
|---|---|---|
| `get_pdf_info` | file | `PdfFileDataSource.getPageCount` |
| `split_pdf` | file, ranges[{from,to}] | `PdfFileDataSource.splitPdf` |
| `merge_pdfs` | files[] (2 or more) | `PdfFileDataSource.mergePdfs`, two at a time |
| `compress_pdf` | file, level (low/recommended/extreme) | `PdfToolsDataSource.compress` |
| `add_watermark` | file, text, font_size, opacity, rotation | `PdfFileDataSource.addWatermarkToPdf` |
| `lock_pdf` | file | `PdfFileDataSource.addPasswordToPdf` |
| `unlock_pdf` | file | `PdfToolsDataSource.unlock` |
| `pdf_to_images` | file | `PdfToolsDataSource.pdfToImages` |
| `find_pdfs` | query, limit | Walks phone storage, matches file names (debug build only) |
| `search_in_pdfs` | files[], text | PDFBox text search per page; returns page numbers, never the text |

Left out: Sign PDF and Images to PDF, because both need the user to act on screen.

## Find and search (added 10 Dec 2026)

- `find_pdfs` needs "All files access" (`MANAGE_EXTERNAL_STORAGE`). It is declared in
  the debug manifest only. Google Play restricts this permission, so it
  must not reach the main manifest before a Play declaration is approved.
- `search_in_pdfs` reports `no_text` for scanned PDFs instead of `not_found`. OCR is not wired in.
- Limits per call: 40 files, 60 pages per file, 30 MB per file, 30 seconds in total.

## Three design decisions

1. **File ids, not paths.** The model sees `input`, `out_1`, `out_2`. It cannot
   invent a path, and the output of one tool feeds the next.
2. **Passwords never reach the model.** `lock_pdf` and `unlock_pdf` take no
   password argument; the executor asks the user through `PasswordProvider`.
3. **Errors are messages for the model.** A wrong page range returns
   "Range 9-12 is not valid. The PDF has 8 pages", so the agent can correct itself.

## Example

"Page 3 se 7 nikalo, phir compress karo" should become:

1. `split_pdf {file:"input", ranges:[{from:3,to:7}]}` -> `{files:["out_1"]}`
2. `compress_pdf {file:"out_1"}` -> `{file:"out_2", original_bytes, new_bytes}`

## Next: Phase 1

- Add Firebase AI Logic and send `PdfAgentTools.all` as function declarations.
- Agent loop: model reply -> tool calls -> `PdfToolExecutor.execute` -> results back -> repeat, with a step limit.
- One chat screen with a PDF picker and a password dialog.
