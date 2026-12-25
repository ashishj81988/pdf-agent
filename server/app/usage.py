"""Who used how much: tokens and model calls per user per day, a daily limit, and the cost.

    current_user    which user a request belongs to (the X-User-Id header)
    check_budget    refuses a new command (429) once the user's tokens for today are spent
    record          adds one model call to the user's row for today

Kept in a small SQLite file, so a restart does not reset anyone's limit. The apps have no
sign-in yet: each sends a fixed id. With real accounts only `current_user` changes: it would
take the id from a verified login token, because a header can be faked.
"""
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta

from fastapi import Depends, Header, HTTPException

from . import config
from .deps import require_token

UNKNOWN_USER = "unknown"  # callers that send no id share one budget
_VALID_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _connect() -> sqlite3.Connection:
    db = sqlite3.connect(config.USAGE_DB, timeout=5)
    db.execute("""CREATE TABLE IF NOT EXISTS usage (
        day TEXT, user_id TEXT, calls INTEGER, tokens_in INTEGER, tokens_cached INTEGER, tokens_out INTEGER,
        PRIMARY KEY (day, user_id))""")
    return db


def record(user_id: str, tokens_in: int, tokens_out: int, tokens_cached: int = 0):
    with closing(_connect()) as db, db:
        db.execute("""INSERT INTO usage VALUES (?, ?, 1, ?, ?, ?)
            ON CONFLICT (day, user_id) DO UPDATE SET calls = calls + 1,
                tokens_in = tokens_in + excluded.tokens_in,
                tokens_cached = tokens_cached + excluded.tokens_cached,
                tokens_out = tokens_out + excluded.tokens_out""",
                   (date.today().isoformat(), user_id, tokens_in, tokens_cached, tokens_out))


def tokens_today(user_id: str) -> int:
    with closing(_connect()) as db:
        row = db.execute("SELECT tokens_in + tokens_out FROM usage WHERE day = ? AND user_id = ?",
                         (date.today().isoformat(), user_id)).fetchone()
    return row[0] if row else 0


def cost_usd(tokens_in: int, tokens_cached: int, tokens_out: int) -> float:
    """tokens_cached is the part of tokens_in the provider had seen before and bills at a lower price."""
    fresh = tokens_in - tokens_cached
    return (fresh * config.PRICE_IN + tokens_cached * config.PRICE_CACHED + tokens_out * config.PRICE_OUT) / 1_000_000


def report(days: int) -> list[dict]:
    """One row per user per day, newest day first, the biggest user of a day first."""
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    with closing(_connect()) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute(
            "SELECT * FROM usage WHERE day >= ? ORDER BY day DESC, tokens_in + tokens_out DESC", (since,))]
    for r in rows:
        r["cost_usd"] = round(cost_usd(r["tokens_in"], r["tokens_cached"], r["tokens_out"]), 6)
    return rows


def current_user(x_user_id: str = Header(default=""), _: None = Depends(require_token)) -> str:
    if not x_user_id:
        return UNKNOWN_USER
    if not _VALID_ID.fullmatch(x_user_id):
        raise HTTPException(400, "X-User-Id may hold only letters, digits, dot, dash and underscore (64 at most).")
    return x_user_id


def check_budget(user_id: str):
    """Called when a user command starts, never in the middle of one: stopping between two tool
    calls would leave the user with half a job. So a user can overshoot by one command at most."""
    if tokens_today(user_id) >= config.USER_DAILY_TOKENS:
        raise HTTPException(429, "Daily limit reached. It resets at midnight.")


class MeteredAnswerer:
    """Wraps the RAG answerer so its model calls land on the user's account too."""

    def __init__(self, inner, user_id: str):
        self.inner = inner
        self.user_id = user_id

    async def answer(self, question, hits):
        answer = await self.inner.answer(question, hits)
        record(self.user_id, answer.tokens_in, answer.tokens_out, answer.tokens_cached)
        return answer
