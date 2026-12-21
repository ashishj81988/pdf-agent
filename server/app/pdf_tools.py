"""The PDF tools, run on the server, for the standalone chat (chat.py).

In the phone flow the app runs the tools and the server never sees a PDF. Here the
user uploads PDFs to a chat and the server runs the same tools on them with pypdf,
so the whole agent can be tried from a browser.

Rules that carry over from the app:
- The model sees short file ids (input, out_1, pdf_2), never a path or a file name it could alter.
- A tool returns {"ok": True, "result": ...} or {"ok": False, "error": "..."}: an error is a
  message the model reads and acts on, not a crash.
- A password never passes through the model. The user types it into the page and it
  reaches the tool directly.
"""
import io
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.errors import FileNotDecryptedError, PdfReadError, WrongPasswordError

from . import config, rag

COMPRESS_QUALITY = {"low": 80, "recommended": 60, "extreme": 40}
MAX_SEARCH_PAGES = 60

# Tools the server can run. pdf_to_images needs a page renderer this server does not bundle,
# so it is simply not offered and the model has to say it cannot do that.
PHONE_TOOLS_AVAILABLE = ["get_pdf_info", "split_pdf", "merge_pdfs", "compress_pdf", "add_watermark",
                         "lock_pdf", "unlock_pdf", "find_pdfs", "search_in_pdfs", "open_pdf"]

ASK_PDF = {
    "name": "ask_pdf",
    "description": (
        "Answers a question about what one PDF says, using only that PDF's text, and returns the "
        "answer with the page numbers it came from. Use it for any question about a PDF's content: "
        "amounts, dates, rules, names, 'what does it say about ...'. Pass the user's question in "
        "the user's own words and language. If 'found' is false the PDF does not contain the answer: "
        "say so and do not guess. Give the user the answer together with its page numbers. "
        "To find which pages contain an exact word or phrase, use search_in_pdfs instead."),
    "parameters": {
        "type": "object",
        "properties": {
            "file": {"type": "string", "description": "Workspace id of the PDF to read, e.g. 'input'."},
            "question": {"type": "string", "description": "The question, as the user asked it."},
        },
        "required": ["file", "question"],
    },
}

PROMPT_ADDENDUM = """

In this chat the files are PDFs the user uploaded. find_pdfs lists and searches those uploads.
To answer a question about what a PDF says, call ask_pdf and report its answer with the page
numbers; never answer such a question from your own knowledge. If a tool says a password is
needed, ask the user to type it into the password box and send the command again."""


class ToolError(Exception):
    """A problem the model should be told about, in words it can act on."""


@dataclass
class Workspace:
    """One chat's files. Deleted with the chat."""
    root: Path
    files: dict[str, Path] = field(default_factory=dict)   # id -> path on the server
    names: dict[str, str] = field(default_factory=dict)    # id -> name shown to the user
    opened: list[str] = field(default_factory=list)        # ids the model asked to open, for the page
    indexes: dict[str, rag.Document] = field(default_factory=dict)  # id -> embedded chunks, built on first question
    password: str | None = None                            # set per message, never stored in the history

    def add_upload(self, name: str, data: bytes) -> str:
        if len(self.files) >= config.CHAT_MAX_FILES:
            raise ToolError(f"A chat can hold at most {config.CHAT_MAX_FILES} files.")
        clean = re.sub(r"[^\w .()-]", "_", Path(name or "document.pdf").name)[:80] or "document.pdf"
        if not clean.lower().endswith(".pdf"):
            clean += ".pdf"
        try:
            PdfReader(io.BytesIO(data))
        except Exception as e:
            raise ToolError(f"Could not read this as a PDF: {str(e)[:150]}")
        file_id = "input" if "input" not in self.files else self._next_id("pdf")
        return self._store(file_id, clean, data)

    def describe(self) -> str:
        """The line the app also puts in front of every command."""
        return ", ".join(f"{i} ({self.names[i]})" for i in self.files) or "none"

    def listing(self) -> list[dict]:
        return [{"id": i, "name": self.names[i], "size_kb": max(1, p.stat().st_size // 1024),
                 "kind": "upload" if i == "input" or i.startswith("pdf_") else "result"}
                for i, p in self.files.items()]

    def path(self, file_id) -> Path:
        if file_id not in self.files:
            raise ToolError(f"No file with id '{file_id}'. Available ids: {', '.join(self.files) or 'none'}")
        return self.files[file_id]

    def save_output(self, source_id: str, suffix: str, writer: PdfWriter) -> str:
        buffer = io.BytesIO()
        writer.write(buffer)
        stem = Path(self.names[source_id]).stem[:50]
        return self._store(self._next_id("out"), f"{stem}_{suffix}.pdf", buffer.getvalue())

    def remove(self, file_id: str):
        self.files.pop(file_id).unlink(missing_ok=True)
        self.names.pop(file_id, None)

    def delete(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _next_id(self, prefix: str) -> str:
        n = 1
        while f"{prefix}_{n}" in self.files:
            n += 1
        return f"{prefix}_{n}"

    def _store(self, file_id: str, name: str, data: bytes) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{file_id}.pdf"  # the name on disk comes from the id, never from the upload
        path.write_bytes(data)
        self.files[file_id], self.names[file_id] = path, name
        return file_id


def _reader(ws: Workspace, file_id: str) -> PdfReader:
    try:
        reader = PdfReader(str(ws.path(file_id)))
    except PdfReadError as e:
        raise ToolError(f"Could not read the PDF: {e}")
    if reader.is_encrypted:
        raise ToolError("This PDF is password protected. Unlock it first.")
    return reader


def _password(ws: Workspace, action: str) -> str:
    if not ws.password:
        raise ToolError(f"{action} needs a password. Ask the user to type it into the password box "
                        "and send the command again. Do not retry now.")
    return ws.password


# -------------------------------------------------------------------------- tools

def get_pdf_info(ws, file):
    return {"file": file, "name": ws.names.get(file, ""), "pages": len(_reader(ws, file).pages)}


def _page_ranges(ranges, total: int) -> list[tuple[int, int]]:
    """Reads [{from,to}, ...] and checks every range against the document's length."""
    parsed = []
    for r in ranges:
        if not isinstance(r, dict) or "from" not in r:
            raise ToolError("Each range must be an object {from,to}.")
        start, end = int(r["from"]), int(r.get("to", r["from"]))
        if start < 1 or end > total or start > end:
            raise ToolError(f"Range {start}-{end} is not valid. The PDF has {total} pages (1 to {total}).")
        parsed.append((start, end))
    return parsed


def split_pdf(ws, file, ranges):
    reader = _reader(ws, file)
    total = len(reader.pages)
    if not ranges:
        raise ToolError("'ranges' needs at least one {from,to}.")
    parsed = _page_ranges(ranges, total)
    ids = []
    for start, end in parsed:
        writer = PdfWriter()
        for page in reader.pages[start - 1:end]:
            writer.add_page(page)
        ids.append(ws.save_output(file, f"pages_{start}-{end}", writer))
    return {"files": ids, "source_pages": total}


def merge_pdfs(ws, files):
    if not files or len(files) < 2:
        raise ToolError("merge_pdfs needs at least two file ids.")
    writer = PdfWriter()
    for file_id in files:
        writer.append(_reader(ws, file_id))
    return {"file": ws.save_output(files[0], "merged", writer)}


def compress_pdf(ws, file, level="recommended"):
    quality = COMPRESS_QUALITY.get((level or "recommended").lower())
    if quality is None:
        raise ToolError(f"'level' must be low, recommended or extreme, not '{level}'.")
    writer = PdfWriter(clone_from=_reader(ws, file))
    for page in writer.pages:
        for image in page.images:
            image.replace(image.image, quality=quality)
        page.compress_content_streams()
    original = ws.path(file).stat().st_size
    out = ws.save_output(file, "compressed", writer)
    new = ws.files[out].stat().st_size
    if new >= original:
        ws.remove(out)
        raise ToolError("This PDF is already optimized. It cannot be made smaller.")
    return {"file": out, "original_bytes": original, "new_bytes": new}


def add_watermark(ws, file, text, pages=None, font_size=50, opacity=0.5, rotation=-45):
    """'pages' limits where the stamp goes. The output is always the whole document."""
    from reportlab.pdfgen import canvas

    if not (text or "").strip():
        raise ToolError("'text' is required and cannot be empty.")
    writer = PdfWriter(clone_from=_reader(ws, file))
    total = len(writer.pages)
    wanted = sorted({n for start, end in _page_ranges(pages, total) for n in range(start, end + 1)}) if pages \
        else list(range(1, total + 1))
    for number, page in enumerate(writer.pages, start=1):
        if number not in wanted:
            continue
        width, height = float(page.mediabox.width), float(page.mediabox.height)
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=(width, height))
        c.setFillGray(0.5, max(0.0, min(1.0, float(opacity))))
        c.setFont("Helvetica-Bold", float(font_size))
        c.translate(width / 2, height / 2)
        c.rotate(-float(rotation))  # the app's angle is clockwise, reportlab's is counter-clockwise
        c.drawCentredString(0, 0, text.strip())
        c.save()
        buffer.seek(0)
        page.merge_page(PdfReader(buffer).pages[0])
    return {"file": ws.save_output(file, "watermarked", writer), "pages_in_file": total, "pages_stamped": wanted}


def lock_pdf(ws, file):
    writer = PdfWriter(clone_from=_reader(ws, file))
    writer.encrypt(_password(ws, "Locking a PDF"), algorithm="AES-256")
    return {"file": ws.save_output(file, "locked", writer)}


def unlock_pdf(ws, file):
    reader = PdfReader(str(ws.path(file)))
    if not reader.is_encrypted:
        raise ToolError("This PDF has no password. It is already unlocked.")
    if not reader.decrypt(_password(ws, "Unlocking a PDF")):
        raise ToolError("Wrong password. Ask the user to check it. Do not retry.")
    return {"file": ws.save_output(file, "unlocked", PdfWriter(clone_from=reader))}


def find_pdfs(ws, query="", limit=20, sort="newest"):
    words = [w for w in (query or "").lower().replace(",", " ").split() if len(w) >= 2]
    limit = max(1, min(50, int(limit or 20)))
    sort = (sort or "newest").lower()
    if sort not in ("newest", "largest", "smallest"):
        raise ToolError("'sort' must be newest, largest or smallest.")
    matched = [i for i in ws.files if not words or any(w in ws.names[i].lower() for w in words)]
    # Sorted before the limit is applied, so "the largest PDF" is the largest of all of them.
    if sort == "newest":
        matched.sort(key=lambda i: ws.files[i].stat().st_mtime, reverse=True)
    else:
        matched.sort(key=lambda i: ws.files[i].stat().st_size, reverse=(sort == "largest"))
    return {"pdfs_on_device": len(ws.files), "matched": len(matched), "returned": len(matched[:limit]),
            "sorted_by": sort,
            "files": [{"file": i, "name": ws.names[i], "size_kb": max(1, ws.files[i].stat().st_size // 1024)}
                      for i in matched[:limit]]}


def _normalize(text):
    return " ".join((text or "").lower().split())  # PDF text breaks lines mid-phrase


def search_in_pdfs(ws, files, text):
    phrase = _normalize(text)
    if len(phrase) < 2:
        raise ToolError("'text' must be at least 2 characters.")
    if not files:
        raise ToolError("'files' needs at least one file id.")
    results = [_search_one(ws, file_id, phrase) for file_id in files]
    return {"searched_for": phrase, "files_with_match": sum(r["status"] == "found" for r in results), "results": results}


def _search_one(ws, file_id, phrase):
    """Only page numbers and counts are returned, never the document's text."""
    if file_id not in ws.files:
        return {"file": file_id, "status": "error", "detail": "unknown file id"}
    base = {"file": file_id, "name": ws.names[file_id]}
    try:
        reader = PdfReader(str(ws.files[file_id]))
        if reader.is_encrypted:
            return {**base, "status": "locked"}
        pages = min(len(reader.pages), MAX_SEARCH_PAGES)
        hits, matches, characters = [], 0, 0
        for number in range(1, pages + 1):
            page_text = _normalize(reader.pages[number - 1].extract_text())
            characters += len(page_text)
            count = page_text.count(phrase)
            if count:
                hits.append(number)
                matches += count
        if hits:
            return {**base, "status": "found", "pages": hits, "matches": matches, "pages_searched": pages}
        # Almost no text on any page means a scan: "not found" would be a wrong answer.
        return {**base, "status": "no_text" if characters < 20 * pages else "not_found", "pages_searched": pages}
    except (FileNotDecryptedError, WrongPasswordError):
        return {**base, "status": "locked"}
    except Exception as e:
        return {**base, "status": "error", "detail": str(e) or "could not read the file"}


def open_pdf(ws, file):
    ws.path(file)
    if file not in ws.opened:
        ws.opened.append(file)  # the page shows it; a server has no screen to open a file on
    return {"file": file, "name": ws.names[file], "sent_to_viewer": True}


async def ask_pdf(ws, embedder, answerer, file, question):
    if not (question or "").strip():
        raise ToolError("'question' is required.")
    if file not in ws.indexes:  # embed a PDF once per chat, on its first question
        path = ws.path(file)
        try:
            pages = rag.extract_pages(path.read_bytes())
        except rag.RagError as e:
            raise ToolError(e.message)
        chunks = rag.chunk_pages(pages)
        if not chunks:
            raise ToolError("This PDF has no text to read. It is probably scanned images.")
        vectors = await embedder.embed_documents([c.text for c in chunks])
        ws.indexes[file] = rag.Document(id=file, name=ws.names[file], pages=len(pages), chunks=chunks, vectors=vectors)
    answer, hits = await rag.ask(ws.indexes[file], embedder, answerer, question.strip(), config.RAG_TOP_K)
    return {"answer": answer.text, "found": answer.found, "pages": answer.pages,
            "pages_read": sorted({h.chunk.page for h in hits})}


SYNC_TOOLS = {f.__name__: f for f in (get_pdf_info, split_pdf, merge_pdfs, compress_pdf, add_watermark,
                                      lock_pdf, unlock_pdf, find_pdfs, search_in_pdfs, open_pdf)}


async def run_tool(ws: Workspace, name: str, args: dict, embedder=None, answerer=None) -> dict:
    """Never raises: whatever goes wrong becomes an error the model can read."""
    try:
        if name == "ask_pdf":
            return {"ok": True, "result": await ask_pdf(ws, embedder, answerer, **(args or {}))}
        if name not in SYNC_TOOLS:
            return {"ok": False, "error": f"Unknown tool '{name}'."}
        return {"ok": True, "result": SYNC_TOOLS[name](ws, **(args or {}))}
    except ToolError as e:
        return {"ok": False, "error": str(e)}
    except TypeError as e:  # a missing or misspelled argument
        return {"ok": False, "error": f"Bad arguments for {name}: {e}"}
    except Exception as e:
        return {"ok": False, "error": f"Tool '{name}' failed: {str(e)[:200]}"}
