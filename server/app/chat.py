"""Standalone chat: the whole agent on the server, usable from a browser.

    POST   /v1/chats                          start a chat
    POST   /v1/chats/{id}/files?name=x.pdf    upload a PDF (the request body) -> its file id
    POST   /v1/chats/{id}/messages            a command or a question -> reply, steps, files
    GET    /v1/chats/{id}/files/{file_id}     download an uploaded or produced PDF
    DELETE /v1/chats/{id}                     delete the chat and its files

The phone flow (main.py) hands tool calls to the app. Here the server runs them itself
(pdf_tools.py) in a loop until the model answers with text, and question answering over
a PDF is one more tool, ask_pdf. So one agent both acts ("extract pages 3 to 7") and
answers ("what is the notice period?").
"""
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config, pdf_tools, rag, usage
from .deps import get_answerer, get_embedder, get_llm, require_token, write_trace
from .llm import Conversation, Llm
from .spec import load_spec

router = APIRouter(prefix="/v1/chats", dependencies=[Depends(require_token)])


@dataclass
class Chat:
    id: str
    conversation: Conversation
    workspace: pdf_tools.Workspace
    user_id: str = ""
    last_used: float = field(default_factory=time.time)


class ChatStore:
    """Chats in memory, their files on disk. An expired chat takes its files with it."""

    def __init__(self):
        self._chats: dict[str, Chat] = {}

    def create(self, conversation: Conversation, user_id: str = "") -> Chat:
        self._drop_expired()
        if len(self._chats) >= config.CHAT_MAX_CHATS:
            self.remove(min(self._chats.values(), key=lambda c: c.last_used).id)
        chat_id = secrets.token_urlsafe(16)
        chat = Chat(chat_id, conversation, pdf_tools.Workspace(config.CHAT_DIR / chat_id), user_id)
        self._chats[chat_id] = chat
        return chat

    def get(self, chat_id: str) -> Chat:
        self._drop_expired()
        chat = self._chats.get(chat_id)
        if chat is None:
            raise HTTPException(404, "Unknown or expired chat. Start a new one.")
        chat.last_used = time.time()
        return chat

    def remove(self, chat_id: str) -> bool:
        chat = self._chats.pop(chat_id, None)
        if chat:
            chat.workspace.delete()
        return chat is not None

    def clear(self):
        for chat_id in list(self._chats):
            self.remove(chat_id)

    def _drop_expired(self):
        cutoff = time.time() - config.SESSION_TTL_SECONDS
        for chat_id in [k for k, c in self._chats.items() if c.last_used < cutoff]:
            self.remove(chat_id)


chats = ChatStore()


# ------------------------------------------------------------------------- schemas

class ChatStarted(BaseModel):
    chat_id: str
    model: str
    tools: list[str]


class FileInfo(BaseModel):
    id: str
    name: str
    size_kb: int
    kind: str = Field(description="'upload' or 'result'")


class ChatMessage(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    password: str | None = Field(default=None, max_length=200, description=(
        "For lock_pdf and unlock_pdf. It goes straight to the tool: it is not added to the "
        "conversation, not sent to the model and not written to the trace."))


class Step(BaseModel):
    tool: str
    args: dict
    ok: bool
    detail: str = Field(description="The tool's error, or a one-line summary of its result.")


class ChatReply(BaseModel):
    reply: str
    steps: list[Step]
    files: list[FileInfo]
    opened: list[str] = Field(description="File ids the agent opened for the user in this turn.")


# -------------------------------------------------------------------------- routes

@router.post("", response_model=ChatStarted)
def start_chat(user_id: str = Depends(usage.current_user)):
    prompt, tools = load_spec()
    offered = [t for t in tools if t["name"] in pdf_tools.PHONE_TOOLS_AVAILABLE] + [pdf_tools.ASK_PDF]
    chat = chats.create(Conversation(system_prompt=prompt + pdf_tools.PROMPT_ADDENDUM, tools=offered), user_id)
    return ChatStarted(chat_id=chat.id, model=config.MODEL, tools=[t["name"] for t in offered])


@router.post("/{chat_id}/files", response_model=FileInfo)
async def upload_file(chat_id: str, request: Request, name: str = "document.pdf"):
    """The body is the PDF itself (Content-Type: application/pdf); the file name goes in ?name=."""
    chat = chats.get(chat_id)
    if int(request.headers.get("content-length") or 0) > config.RAG_MAX_BYTES:
        raise HTTPException(413, f"The PDF is larger than {config.RAG_MAX_BYTES // (1024 * 1024)} MB.")
    data = await request.body()
    if len(data) > config.RAG_MAX_BYTES:
        raise HTTPException(413, f"The PDF is larger than {config.RAG_MAX_BYTES // (1024 * 1024)} MB.")
    try:
        file_id = chat.workspace.add_upload(name, data)
    except pdf_tools.ToolError as e:
        raise HTTPException(422, str(e))
    return next(f for f in chat.workspace.listing() if f["id"] == file_id)


@router.get("/{chat_id}/files/{file_id}")
def download_file(chat_id: str, file_id: str):
    workspace = chats.get(chat_id).workspace
    if file_id not in workspace.files:
        raise HTTPException(404, "No such file in this chat.")
    return FileResponse(workspace.files[file_id], media_type="application/pdf", filename=workspace.names[file_id])


@router.delete("/{chat_id}")
def delete_chat(chat_id: str):
    if not chats.remove(chat_id):
        raise HTTPException(404, "Unknown or expired chat.")
    return {"deleted": True}


@router.post("/{chat_id}/messages", response_model=ChatReply)
async def post_message(chat_id: str, body: ChatMessage, llm: Llm = Depends(get_llm),
                       embedder: rag.Embedder = Depends(get_embedder),
                       answerer: rag.Answerer = Depends(get_answerer)):
    chat = chats.get(chat_id)
    usage.check_budget(chat.user_id)
    answerer = usage.MeteredAnswerer(answerer, chat.user_id)
    workspace, conversation = chat.workspace, chat.conversation
    history_before = len(conversation.history)
    workspace.password, workspace.opened = body.password or None, []
    # The same first line the app sends, so the model always knows which file ids exist. The reply
    # language is decided here, per message: left to the model, one Hinglish command made it answer
    # every later English message in Hinglish too.
    conversation.history.append(llm.user_text(
        f"Workspace files: {workspace.describe()}\n\n"
        f"Reply in: {rag.answer_language(body.text)}\nUser command: {body.text}"))

    steps: list[Step] = []
    try:
        while True:
            started = time.time()
            try:
                reply = await llm.next_reply(conversation)
            except Exception as e:
                _trace(chat, started, error=str(e)[:300])
                del conversation.history[history_before:]  # forget the failed turn so the user can send it again
                raise HTTPException(502, f"The model call failed: {str(e)[:300]}")
            usage.record(chat.user_id, reply.tokens_in, reply.tokens_out, reply.tokens_cached)
            _trace(chat, started, tokens_in=reply.tokens_in, tokens_cached=reply.tokens_cached, tokens_out=reply.tokens_out,
                   tool_calls=[c.name for c in reply.tool_calls])
            conversation.history.append(reply.content)
            if not reply.tool_calls:
                text = reply.text or "Done."
                break
            if len(steps) + len(reply.tool_calls) > config.MAX_TOOL_CALLS:
                # A confused model must not loop (and bill) forever. Same limit as the app's loop.
                conversation.history.pop()
                text = f"Stopped after {config.MAX_TOOL_CALLS} steps. Try a shorter command."
                break
            results = []
            for call in reply.tool_calls:
                started = time.time()
                payload = await pdf_tools.run_tool(workspace, call.name, call.args, embedder, answerer)
                _trace(chat, started, tool=call.name, ok=payload["ok"])
                steps.append(Step(tool=call.name, args=call.args, ok=payload["ok"], detail=_summary(payload)))
                results.append((call.name, payload))
            conversation.history.append(llm.tool_results(results))
    finally:
        workspace.password = None  # held only for the length of one request

    return ChatReply(reply=text, steps=steps, files=workspace.listing(), opened=workspace.opened)


def _summary(payload: dict) -> str:
    if not payload["ok"]:
        return payload["error"]
    result = payload["result"]
    if "answer" in result:
        return f"{result['answer']} (pages {result['pages']})" if result["found"] else "Not in the document."
    parts = [f"{k}: {v}" for k, v in result.items() if isinstance(v, (str, int, float, bool, list)) and k != "results"]
    return ", ".join(parts)[:200]


def _trace(chat: Chat, started: float, **extra):
    """Tool names, counts and timings only: no command, answer, file name or password."""
    write_trace({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "chat": chat.id, "user": chat.user_id,
                 "model": config.MODEL, "ms": round((time.time() - started) * 1000), **extra})
