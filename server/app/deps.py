"""What every route needs: the token check, the model clients and the trace file.

The clients are created on first use, so the server starts (and /health answers)
even without an API key. Tests replace them through FastAPI's dependency overrides.
"""
import json
import logging
import secrets
from datetime import datetime

from fastapi import Header, HTTPException

from . import config, rag
from .llm import GeminiLlm, Llm

log = logging.getLogger("pdf_agent")
_llm: Llm | None = None
_embedder: rag.Embedder | None = None
_answerer: rag.Answerer | None = None


def _need_key():
    if not config.API_KEY:
        raise HTTPException(503, "The server has no GOOGLE_API_KEY configured.")


def get_llm() -> Llm:
    global _llm
    if _llm is None:
        _need_key()
        _llm = GeminiLlm(config.API_KEY, config.MODEL)
    return _llm


def get_embedder() -> rag.Embedder:
    global _embedder
    if _embedder is None:
        _need_key()
        _embedder = rag.GeminiEmbedder(config.API_KEY, config.EMBED_MODEL, config.EMBED_DIMENSIONS)
    return _embedder


def get_answerer() -> rag.Answerer:
    global _answerer
    if _answerer is None:
        _need_key()
        _answerer = rag.GeminiAnswerer(config.API_KEY, config.MODEL)
    return _answerer


def require_token(authorization: str = Header(default="")):
    """A shared secret keeps strangers from spending the API key.

    This is enough for development on your own network. A public deployment
    should verify a Firebase App Check or Auth token here instead: a secret
    shipped inside an app can be extracted from the APK.
    """
    if not config.SERVER_TOKEN:
        raise HTTPException(503, "The server has no AGENT_SERVER_TOKEN configured.")
    if not secrets.compare_digest(authorization, f"Bearer {config.SERVER_TOKEN}"):
        raise HTTPException(401, "Missing or wrong bearer token.")


def write_trace(record: dict):
    """One JSON line per model call: what a tracing tool such as Langfuse would record."""
    line = json.dumps(record, ensure_ascii=False)
    log.info(line)
    try:
        config.TRACE_DIR.mkdir(exist_ok=True)
        with open(config.TRACE_DIR / f"{datetime.now():%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass  # tracing must never break a request
