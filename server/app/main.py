"""PDF Agent server: the brain on the server, the hands on the phone.

The server owns the system prompt, the tool list and the model. The app owns the
tools: it sends the user's command, the server answers with the tool calls the
model wants, the app runs them on the device and posts the results back, until
the server answers with text.

    POST /v1/sessions                     start a conversation
    POST /v1/sessions/{id}/messages       a user command      -> reply or tool calls
    POST /v1/sessions/{id}/tool-results   results of the calls -> reply or more tool calls

Question answering over a PDF (RAG, see rag.py). Here the PDF does travel to the server:

    POST   /v1/documents                  the PDF as the request body -> document id
    POST   /v1/documents/{id}/questions   a question -> answer with page numbers
    DELETE /v1/documents/{id}             forget the document

Usage per user and the daily limit (usage.py): GET /v1/usage, and its page at /usage.

Standalone chat, where the server runs the tools itself (chat.py), and its web page at /.

Run it from the server/ folder:

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import time
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config, rag, usage
from .deps import get_answerer, get_embedder, get_llm, require_token, write_trace
from .llm import Conversation, Llm, Reply
from .sessions import Session, SessionStore
from .spec import load_spec

app = FastAPI(title="PDF Agent server", version="0.2.0")
store = SessionStore()
documents = rag.DocumentStore()


# ------------------------------------------------------------------------- schemas

class StartRequest(BaseModel):
    client_tools: list[str] = Field(description="Names of the tools this app version can run.")
    app_version: str = ""


class StartResponse(BaseModel):
    session_id: str
    model: str
    tools: list[str]


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class ToolResult(BaseModel):
    name: str
    payload: dict


class ToolResultsRequest(BaseModel):
    results: list[ToolResult]


class ToolCallOut(BaseModel):
    name: str
    args: dict


class TurnResponse(BaseModel):
    reply: str | None = None
    tool_calls: list[ToolCallOut] = []


class DocumentResponse(BaseModel):
    document_id: str
    name: str
    pages: int
    chunks: int
    pages_without_text: int


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class Source(BaseModel):
    page: int
    score: float
    text: str
    used: bool = Field(description="True when the model named this passage's page as a source.")


class AnswerResponse(BaseModel):
    answer: str
    found: bool
    pages: list[int]
    sources: list[Source]


# ------------------------------------------------------------------------- helpers

def session_or_404(session_id: str) -> Session:
    session = store.get(session_id)
    if session is None:
        raise HTTPException(404, "Unknown or expired session. Start a new one.")
    return session


def trace(session: Session, step: str, started: float, reply: Reply | None = None, **extra):
    """One JSON line per model call: what a tracing tool such as Langfuse would record."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session": session.id, "user": session.user_id, "step": step, "model": config.MODEL,
        "ms": round((time.time() - started) * 1000), **extra,
    }
    if reply is not None:
        record.update(tokens_in=reply.tokens_in, tokens_cached=reply.tokens_cached, tokens_out=reply.tokens_out,
                      tool_calls=[{"name": c.name, "args": c.args} for c in reply.tool_calls],
                      reply=reply.text)
    write_trace(record)


async def advance(session: Session, llm: Llm, step: str) -> TurnResponse:
    started = time.time()
    try:
        reply = await llm.next_reply(session.conversation)
    except HTTPException:
        raise
    except Exception as e:
        trace(session, step, started, error=str(e)[:300])
        # Drop the turn that failed so the history stays valid for a retry.
        session.conversation.history.pop()
        raise HTTPException(502, f"The model call failed: {str(e)[:300]}")

    usage.record(session.user_id, reply.tokens_in, reply.tokens_out, reply.tokens_cached)
    session.tool_calls_this_message += len(reply.tool_calls)
    if session.tool_calls_this_message > config.MAX_TOOL_CALLS:
        # A confused model must not loop (and bill) forever. Same limit as the app's own loop.
        trace(session, step, started, reply, stopped="tool call limit")
        session.conversation.history.pop()
        session.pending = []
        return TurnResponse(reply=f"Stopped after {config.MAX_TOOL_CALLS} steps. Try a shorter command.")

    session.conversation.history.append(reply.content)
    session.pending = reply.tool_calls
    trace(session, step, started, reply)
    return TurnResponse(
        reply=None if reply.tool_calls else (reply.text or "Done."),
        tool_calls=[ToolCallOut(name=c.name, args=c.args) for c in reply.tool_calls],
    )


# -------------------------------------------------------------------------- routes

@app.get("/health")
def health():
    return {"ok": True, "model": config.MODEL, "has_api_key": bool(config.API_KEY)}


@app.post("/v1/sessions", response_model=StartResponse, dependencies=[Depends(require_token)])
def start_session(body: StartRequest, user_id: str = Depends(usage.current_user)):
    prompt, tools = load_spec()
    # Only offer tools this app version can run. An old app that lacks a new tool keeps working.
    offered = [t for t in tools if t["name"] in set(body.client_tools)]
    if not offered:
        raise HTTPException(400, "None of the client's tools are known to the server.")
    session = store.create(Conversation(system_prompt=prompt, tools=offered), user_id)
    return StartResponse(session_id=session.id, model=config.MODEL, tools=[t["name"] for t in offered])


@app.post("/v1/sessions/{session_id}/messages", response_model=TurnResponse, dependencies=[Depends(require_token)])
async def post_message(session_id: str, body: MessageRequest, llm: Llm = Depends(get_llm)):
    session = session_or_404(session_id)
    if session.pending:
        raise HTTPException(409, "Tool results are still expected for the previous turn.")
    usage.check_budget(session.user_id)
    session.tool_calls_this_message = 0
    session.conversation.history.append(llm.user_text(body.text))
    return await advance(session, llm, "message")


@app.post("/v1/sessions/{session_id}/tool-results", response_model=TurnResponse, dependencies=[Depends(require_token)])
async def post_tool_results(session_id: str, body: ToolResultsRequest, llm: Llm = Depends(get_llm)):
    session = session_or_404(session_id)
    expected = [c.name for c in session.pending]
    got = [r.name for r in body.results]
    if not expected:
        raise HTTPException(409, "No tool calls are waiting for results.")
    if got != expected:
        raise HTTPException(400, f"Expected results for {expected}, in that order, but got {got}.")
    session.conversation.history.append(llm.tool_results([(r.name, r.payload) for r in body.results]))
    waiting, session.pending = session.pending, []
    try:
        return await advance(session, llm, "tool-results")
    except HTTPException:
        session.pending = waiting  # the model call failed: the app may post the same results again
        raise


# ----------------------------------------------------------- question answering (RAG)

def trace_rag(step: str, started: float, document_id: str = "", **extra):
    """Numbers only: no question, passage or answer text, since a PDF can be private."""
    write_trace({
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "document": document_id, "step": step, "ms": round((time.time() - started) * 1000), **extra,
    })


@app.post("/v1/documents", response_model=DocumentResponse, dependencies=[Depends(require_token)])
async def upload_document(request: Request, name: str = "document.pdf",
                          embedder: rag.Embedder = Depends(get_embedder),
                          user_id: str = Depends(usage.current_user)):
    """The body is the PDF itself (Content-Type: application/pdf); the file name goes in ?name=."""
    started = time.time()
    usage.check_budget(user_id)
    declared = int(request.headers.get("content-length") or 0)
    if declared > config.RAG_MAX_BYTES:
        raise HTTPException(413, f"The PDF is larger than {config.RAG_MAX_BYTES // (1024 * 1024)} MB.")
    try:
        document, empty_pages = await rag.index_pdf(documents, embedder, name[:200], await request.body())
    except rag.RagError as e:
        trace_rag("index", started, error=e.message)
        raise HTTPException(e.status, e.message)
    except HTTPException:
        raise
    except Exception as e:
        trace_rag("index", started, error=str(e)[:300])
        raise HTTPException(502, f"The embedding call failed: {str(e)[:300]}")
    trace_rag("index", started, document.id, model=config.EMBED_MODEL, pages=document.pages,
              chunks=len(document.chunks), pages_without_text=empty_pages)
    return DocumentResponse(document_id=document.id, name=document.name, pages=document.pages,
                            chunks=len(document.chunks), pages_without_text=empty_pages)


@app.post("/v1/documents/{document_id}/questions", response_model=AnswerResponse, dependencies=[Depends(require_token)])
async def ask_document(document_id: str, body: QuestionRequest,
                       embedder: rag.Embedder = Depends(get_embedder),
                       answerer: rag.Answerer = Depends(get_answerer),
                       user_id: str = Depends(usage.current_user)):
    usage.check_budget(user_id)
    document = documents.get(document_id)
    if document is None:
        raise HTTPException(404, "Unknown or expired document. Upload it again.")
    started = time.time()
    try:
        answer, hits = await rag.ask(document, embedder, usage.MeteredAnswerer(answerer, user_id), body.question, body.top_k or config.RAG_TOP_K)
    except HTTPException:
        raise
    except Exception as e:
        trace_rag("question", started, document_id, error=str(e)[:300])
        raise HTTPException(502, f"The model call failed: {str(e)[:300]}")
    trace_rag("question", started, document_id, model=config.MODEL, found=answer.found, pages=answer.pages,
              retrieved=[{"page": h.chunk.page, "score": round(h.score, 3)} for h in hits],
              tokens_in=answer.tokens_in, tokens_out=answer.tokens_out)
    return AnswerResponse(
        answer=answer.text, found=answer.found, pages=answer.pages,
        sources=[Source(page=h.chunk.page, score=round(h.score, 3), text=h.chunk.text,
                        used=h.chunk.page in answer.pages) for h in hits],
    )


@app.delete("/v1/documents/{document_id}", dependencies=[Depends(require_token)])
def delete_document(document_id: str):
    if not documents.remove(document_id):
        raise HTTPException(404, "Unknown or expired document.")
    return {"deleted": True}


# --------------------------------------------------------------------------- usage

@app.get("/v1/usage", dependencies=[Depends(require_token)])
def usage_report(days: int = Query(default=7, ge=1, le=90)):
    """Who used how much. Anyone with the shared token can read it; a real server needs an admin role here."""
    return {"daily_limit": config.USER_DAILY_TOKENS, "model": config.MODEL, "rows": usage.report(days)}


@app.get("/usage", include_in_schema=False)
def usage_page():
    return FileResponse(config.ROOT / "app" / "web" / "usage.html", media_type="text/html")


# ------------------------------------------------- standalone chat and its web page

from . import chat  # noqa: E402  (after `app` exists)

app.include_router(chat.router)


@app.get("/", include_in_schema=False)
def web_page():
    """A one-file page for trying the chat. It asks for the server token; nothing is built in."""
    return FileResponse(config.ROOT / "app" / "web" / "index.html", media_type="text/html")
