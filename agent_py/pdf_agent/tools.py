"""The PDF Agent's tools as Python functions, for Google ADK.

Same eleven tools, names and descriptions as the Android app (PdfAgentTools.kt).
The descriptions are not typed here a second time: they are loaded from
evals/tools.json, which export_spec.py generates from the Kotlin source.

Each function returns {"ok": True, "result": {...}} or {"ok": False, "error": "..."},
the same envelope the app sends back to the model, so an error is something the
model can read and act on rather than a crash.
"""
import io
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

from google.adk.tools import ToolContext
from pypdf import PdfReader, PdfWriter
from pypdf.errors import FileNotDecryptedError, PdfReadError, WrongPasswordError

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "workspace"
SPECS = {t["name"]: t for t in json.loads((PROJECT.parent / "evals" / "tools.json").read_text(encoding="utf-8"))}

MAX_SEARCH_FILES = 40
MAX_SEARCH_PAGES = 60
SEARCH_BUDGET_SECONDS = 30
COMPRESS_QUALITY = {"low": 80, "recommended": 60, "extreme": 40}


class ToolError(Exception):
    """A problem the model should be told about, in words it can act on."""


def tool(fn):
    """Give the function the app's description and turn ToolError into the error envelope."""
    spec = SPECS[fn.__name__]
    args = "\n".join(f"    {name}: {p['description']}" for name, p in spec["parameters"]["properties"].items())
    doc = spec["description"] + ("\n\nArgs:\n" + args if args else "")

    def wrapper(*a, **kw):
        try:
            return {"ok": True, "result": fn(*a, **kw)}
        except ToolError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # never let a tool crash the agent run
            return {"ok": False, "error": f"Tool '{fn.__name__}' failed: {e}"}

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = doc
    wrapper.__signature__ = __import__("inspect").signature(fn)  # ADK builds the schema from this
    wrapper.__annotations__ = fn.__annotations__
    return wrapper


# ---------------------------------------------------------------------- workspace
# The model only sees short ids (input, out_1, pdf_1). The id -> path map lives in
# the ADK session state, so it survives across turns of one conversation.

def initial_files() -> dict:
    path = os.environ.get("PDF_AGENT_INPUT", "").strip()
    return {"input": path} if path and Path(path).is_file() else {}


def files_of(state) -> dict:
    files = state.get("files")
    return dict(files) if files is not None else initial_files()


def _path(ctx, file_id: str) -> Path:
    files = files_of(ctx.state)
    if file_id not in files:
        raise ToolError(f"No file with id '{file_id}'. Available ids: {', '.join(files) or 'none'}")
    return Path(files[file_id])


def _register(ctx, path: Path, prefix: str) -> str:
    files = files_of(ctx.state)
    for file_id, known in files.items():
        if known == str(path):
            return file_id
    n = 1 + sum(1 for k in files if k.startswith(prefix + "_"))
    file_id = f"{prefix}_{n}"
    files[file_id] = str(path)
    ctx.state["files"] = files  # assign, not mutate, so ADK records the change
    return file_id


def _new_output(source: Path, suffix: str) -> Path:
    OUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%H%M%S_%f")[:10]
    return OUT_DIR / f"{source.stem[:40]}_{suffix}_{stamp}.pdf"


def _reader(path: Path) -> PdfReader:
    try:
        reader = PdfReader(str(path))
    except PdfReadError as e:
        raise ToolError(f"Could not read the PDF: {e}")
    if reader.is_encrypted:
        raise ToolError("This PDF is password protected. Unlock it first.")
    return reader


def _password(action: str) -> str:
    # On the phone the app shows a dialog. Here the password comes from the environment,
    # so in both versions it never passes through the model.
    password = os.environ.get("PDF_AGENT_PASSWORD", "")
    if not password:
        raise ToolError(f"No password is configured for {action}. Tell the user to set PDF_AGENT_PASSWORD. Do not retry.")
    return password


# -------------------------------------------------------------------------- tools

@tool
def get_pdf_info(file: str, tool_context: ToolContext = None) -> dict:
    path = _path(tool_context, file)
    return {"file": file, "name": path.name, "pages": len(_reader(path).pages)}


@tool
def split_pdf(file: str, ranges: list[dict], tool_context: ToolContext = None) -> dict:
    path = _path(tool_context, file)
    reader = _reader(path)
    total = len(reader.pages)
    if not ranges:
        raise ToolError("'ranges' needs at least one {from,to}.")
    parsed = []
    for r in ranges:
        if not isinstance(r, dict) or "from" not in r:
            raise ToolError("Each range must be an object {from,to}.")
        start, end = int(r["from"]), int(r.get("to", r["from"]))
        if start < 1 or end > total or start > end:
            raise ToolError(f"Range {start}-{end} is not valid. The PDF has {total} pages (1 to {total}).")
        parsed.append((start, end))
    ids = []
    for start, end in parsed:
        writer = PdfWriter()
        for page in reader.pages[start - 1:end]:
            writer.add_page(page)
        out = _new_output(path, f"pages_{start}-{end}")
        with open(out, "wb") as f:
            writer.write(f)
        ids.append(_register(tool_context, out, "out"))
    return {"files": ids, "source_pages": total}


@tool
def merge_pdfs(files: list[str], tool_context: ToolContext = None) -> dict:
    if not files or len(files) < 2:
        raise ToolError("merge_pdfs needs at least two file ids.")
    paths = [_path(tool_context, f) for f in files]
    writer = PdfWriter()
    for path in paths:
        writer.append(_reader(path))
    out = _new_output(paths[0], "merged")
    with open(out, "wb") as f:
        writer.write(f)
    return {"file": _register(tool_context, out, "out")}


@tool
def compress_pdf(file: str, level: str = "recommended", tool_context: ToolContext = None) -> dict:
    path = _path(tool_context, file)
    quality = COMPRESS_QUALITY.get((level or "recommended").lower())
    if quality is None:
        raise ToolError(f"'level' must be low, recommended or extreme, not '{level}'.")
    writer = PdfWriter(clone_from=_reader(path))
    for page in writer.pages:
        for image in page.images:
            image.replace(image.image, quality=quality)
        page.compress_content_streams()
    out = _new_output(path, "compressed")
    with open(out, "wb") as f:
        writer.write(f)
    original, new = path.stat().st_size, out.stat().st_size
    if new >= original:
        out.unlink()
        raise ToolError("This PDF is already optimized. It cannot be made smaller.")
    return {"file": _register(tool_context, out, "out"), "original_bytes": original, "new_bytes": new}


@tool
def add_watermark(file: str, text: str, font_size: float = 50, opacity: float = 0.5, rotation: float = -45,
                  tool_context: ToolContext = None) -> dict:
    from reportlab.pdfgen import canvas  # imported here so the other tools work without reportlab

    path = _path(tool_context, file)
    if not (text or "").strip():
        raise ToolError("'text' is required and cannot be empty.")
    writer = PdfWriter(clone_from=_reader(path))
    for page in writer.pages:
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
    out = _new_output(path, "watermarked")
    with open(out, "wb") as f:
        writer.write(f)
    return {"file": _register(tool_context, out, "out")}


@tool
def lock_pdf(file: str, tool_context: ToolContext = None) -> dict:
    path = _path(tool_context, file)
    writer = PdfWriter(clone_from=_reader(path))
    writer.encrypt(_password("lock_pdf"), algorithm="AES-256")
    out = _new_output(path, "locked")
    with open(out, "wb") as f:
        writer.write(f)
    return {"file": _register(tool_context, out, "out")}


@tool
def unlock_pdf(file: str, tool_context: ToolContext = None) -> dict:
    path = _path(tool_context, file)
    reader = PdfReader(str(path))
    if not reader.is_encrypted:
        raise ToolError("This PDF has no password. It is already unlocked.")
    if not reader.decrypt(_password("unlock_pdf")):
        raise ToolError("Wrong password. Do not retry.")
    writer = PdfWriter(clone_from=reader)
    out = _new_output(path, "unlocked")
    with open(out, "wb") as f:
        writer.write(f)
    return {"file": _register(tool_context, out, "out")}


@tool
def pdf_to_images(file: str, tool_context: ToolContext = None) -> dict:
    _path(tool_context, file)
    # Rendering pages needs a native library (pdfium/poppler) that this small port does not bundle.
    raise ToolError("Saving pages as images is not available in the Python version of the agent. Say so; do not retry.")


@tool
def find_pdfs(query: str = "", limit: int = 20, tool_context: ToolContext = None) -> dict:
    root = Path(os.environ.get("PDF_AGENT_ROOT", "") or PROJECT / "samples").expanduser()
    if not root.is_dir():
        raise ToolError(f"The search folder does not exist: {root}. Tell the user to set PDF_AGENT_ROOT. Do not retry.")
    words = [w for w in (query or "").lower().replace(",", " ").split() if len(w) >= 2]
    limit = max(1, min(50, int(limit or 20)))
    matched, total = [], 0
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]  # skip hidden folders
        for name in names:
            if name.lower().endswith(".pdf"):
                total += 1
                if not words or any(w in name.lower() for w in words):
                    matched.append(Path(folder) / name)
    matched.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    shown = matched[:limit]
    return {
        "pdfs_on_device": total, "matched": len(matched), "returned": len(shown),
        "files": [{"file": _register(tool_context, p, "pdf"), "name": p.name,
                   "folder": "/" + str(p.parent.relative_to(root)).strip("."), "size_kb": p.stat().st_size // 1024}
                  for p in shown],
    }


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())  # PDF text breaks lines mid-phrase


@tool
def search_in_pdfs(files: list[str], text: str, tool_context: ToolContext = None) -> dict:
    phrase = _normalize(text)
    if len(phrase) < 2:
        raise ToolError("'text' must be at least 2 characters.")
    if not files:
        raise ToolError("'files' needs at least one file id.")
    if len(files) > MAX_SEARCH_FILES:
        raise ToolError(f"At most {MAX_SEARCH_FILES} files per call. Split the list.")
    known = files_of(tool_context.state)
    deadline = time.time() + SEARCH_BUDGET_SECONDS
    results = []
    for file_id in files:
        if file_id not in known:
            results.append({"file": file_id, "status": "error", "detail": "unknown file id"})
        elif time.time() > deadline:
            results.append({"file": file_id, "name": Path(known[file_id]).name, "status": "not_searched"})
        else:
            results.append(_search_one(file_id, Path(known[file_id]), phrase))
    return {"searched_for": phrase, "files_with_match": sum(r["status"] == "found" for r in results), "results": results}


def _search_one(file_id: str, path: Path, phrase: str) -> dict:
    """Only page numbers and counts are returned, never the document's text."""
    base = {"file": file_id, "name": path.name}
    try:
        reader = PdfReader(str(path))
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
            out = {**base, "status": "found", "pages": hits, "matches": matches}
        else:
            # Almost no text on any page means a scan: "not found" would be a wrong answer.
            out = {**base, "status": "no_text" if characters < 20 * pages else "not_found"}
        out["pages_searched"] = pages
        if len(reader.pages) > pages:
            out["pages_total"] = len(reader.pages)
        return out
    except (FileNotDecryptedError, WrongPasswordError):
        return {**base, "status": "locked"}
    except Exception as e:
        return {**base, "status": "error", "detail": str(e) or "could not read the file"}


@tool
def open_pdf(file: str, tool_context: ToolContext = None) -> dict:
    path = _path(tool_context, file)
    opener = {"Darwin": ["open"], "Linux": ["xdg-open"]}.get(platform.system())
    if opener and not os.environ.get("PDF_AGENT_NO_OPEN"):
        subprocess.Popen(opener + [str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"file": file, "name": path.name, "sent_to_viewer": True}


ALL = [get_pdf_info, split_pdf, merge_pdfs, compress_pdf, add_watermark, lock_pdf, unlock_pdf,
       pdf_to_images, find_pdfs, search_in_pdfs, open_pdf]

missing = set(SPECS) - {t.__name__ for t in ALL}
if missing:  # a tool was added to the app but not ported here
    raise RuntimeError(f"tools.py has no function for: {sorted(missing)}. Run evals/export_spec.py and add them.")
