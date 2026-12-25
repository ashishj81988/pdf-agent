"""Conversations kept in memory. Fine for one process; a real deployment would use Redis or a database."""
import secrets
import time
from dataclasses import dataclass, field

from . import config
from .llm import Conversation, ToolCall


@dataclass
class Session:
    id: str
    conversation: Conversation
    user_id: str = ""  # who pays for this conversation's model calls
    pending: list[ToolCall] = field(default_factory=list)  # tool calls the app still has to answer
    tool_calls_this_message: int = 0
    last_used: float = field(default_factory=time.time)


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}

    def create(self, conversation: Conversation, user_id: str = "") -> Session:
        self._drop_expired()
        if len(self._sessions) >= config.MAX_SESSIONS:  # forget the least recently used one
            oldest = min(self._sessions.values(), key=lambda s: s.last_used)
            del self._sessions[oldest.id]
        session = Session(id=secrets.token_urlsafe(16), conversation=conversation, user_id=user_id)
        self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> Session | None:
        self._drop_expired()
        session = self._sessions.get(session_id)
        if session:
            session.last_used = time.time()
        return session

    def _drop_expired(self):
        cutoff = time.time() - config.SESSION_TTL_SECONDS
        for session_id in [k for k, s in self._sessions.items() if s.last_used < cutoff]:
            del self._sessions[session_id]
