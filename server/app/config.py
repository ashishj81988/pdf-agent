"""Settings, read from the environment (and from server/.env when it exists)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def load_env_file():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                if value.strip():
                    os.environ.setdefault(key.strip(), value.strip().strip('"'))


load_env_file()

MODEL = os.environ.get("AGENT_MODEL", "gemini-3.5-flash-lite")
API_KEY = os.environ.get("GOOGLE_API_KEY", "").strip()
_SHARED_KEY_FILE = REPO / "evals" / ".api_key"  # one git-ignored file serves the evals, agent_py and this server
if not API_KEY and _SHARED_KEY_FILE.exists():
    API_KEY = _SHARED_KEY_FILE.read_text().strip()
SERVER_TOKEN = os.environ.get("AGENT_SERVER_TOKEN", "")
MAX_TOOL_CALLS = int(os.environ.get("AGENT_MAX_TOOL_CALLS", "8"))  # per user message, as in the app
SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 500

# One source of truth: both files are generated from the Kotlin source by evals/export_spec.py.
SYSTEM_PROMPT_FILE = REPO / "evals" / "system_prompt.txt"
TOOLS_FILE = REPO / "evals" / "tools.json"
TRACE_DIR = ROOT / "traces"

# Usage per user (usage.py). A limit of 500,000 tokens is roughly 180 model calls.
USAGE_DB = ROOT / "usage.db"
USER_DAILY_TOKENS = int(os.environ.get("USER_DAILY_TOKENS", "500000"))
# US dollars per million tokens for gemini-3.5-flash-lite, paid tier, December 2026
# (ai.google.dev/pricing). Change them together with AGENT_MODEL. The free tier costs nothing.
PRICE_IN = float(os.environ.get("PRICE_IN", "0.30"))
PRICE_CACHED = float(os.environ.get("PRICE_CACHED", "0.03"))
PRICE_OUT = float(os.environ.get("PRICE_OUT", "2.50"))

# Question answering over a PDF (RAG): see rag.py
EMBED_MODEL = os.environ.get("AGENT_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIMENSIONS = int(os.environ.get("AGENT_EMBED_DIMENSIONS", "768"))
RAG_CHUNK_CHARS = int(os.environ.get("RAG_CHUNK_CHARS", "800"))
RAG_CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "120"))
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "4"))  # passages given to the model per question
# "vector", "bm25", "hybrid" or "rrf". The retrieval eval (evals/run_retrieval_eval.py) found no gain
# from hybrid on questions it was not tuned on, so the default stays "vector".
RAG_SEARCH = os.environ.get("RAG_SEARCH", "vector")
# The most a word match can add to a cosine score in hybrid mode. Cosine scores of neighbouring
# passages differ by about 0.04 here, so a bonus much above that overrules the meaning score.
RAG_HYBRID_ALPHA = float(os.environ.get("RAG_HYBRID_ALPHA", "0.03"))
RAG_MAX_BYTES = 20 * 1024 * 1024
RAG_MAX_PAGES = 300
RAG_MAX_DOCUMENTS = 50
RAG_DOCUMENT_TTL_SECONDS = 60 * 60

# Standalone chat: the server runs the PDF tools itself on uploaded files (chat.py, pdf_tools.py)
CHAT_DIR = ROOT / "chat_files"   # git-ignored; one folder per chat, deleted when the chat expires
CHAT_MAX_FILES = 12
CHAT_MAX_CHATS = 50
