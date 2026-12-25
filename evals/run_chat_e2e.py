#!/usr/bin/env python3
"""End-to-end eval of the standalone chat: real model, real tools, real PDFs.

run_eval.py scores which tools the model picks, with fake tools. This one sends each
command through the server's own HTTP API and then opens the PDFs that came out: does
the file have the right pages, is the watermark on every page, is it really locked?

    cd server && source .venv/bin/activate
    python ../evals/run_chat_e2e.py --limit 3       a quick look
    python ../evals/run_chat_e2e.py                 22 cases, about 15 minutes on the free tier

The server does not need to be running: the script loads the same FastAPI app in this
process. Only the model calls are slowed down, to stay under the free tier's limit.
"""
import argparse
import asyncio
import io
import json
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

from fastapi.testclient import TestClient  # noqa: E402
from pypdf import PdfReader, PdfWriter  # noqa: E402

from app import config, deps, main  # noqa: E402

CASES_FILE = Path(__file__).resolve().parent / "chat_cases.json"
RESULTS = Path(__file__).resolve().parent / "results"
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
HINGLISH = re.compile(r"\b(hai|hain|ka|ki|ke|ko|mein|nahi|gaya|gaye|gayi|diya|diye|kar|karo|se|aur|milta|kiya)\b", re.I)


class Slowed:
    """Wraps a model client: waits between calls and retries when the service is busy."""

    def __init__(self, inner, method: str, pace: dict):
        self._inner, self._method, self._pace = inner, method, pace

    def __getattr__(self, name):
        if name != self._method:
            return getattr(self._inner, name)

        async def call(*args, **kwargs):
            for attempt in range(4):
                delay = self._pace["last"] + self._pace["gap"] - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                self._pace["last"] = time.time()
                self._pace["calls"] += 1
                try:
                    return await getattr(self._inner, self._method)(*args, **kwargs)
                except Exception as e:
                    busy = any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded"))
                    if not busy or attempt == 3:
                        raise
                    print(f"      busy, waiting {20 * (attempt + 1)}s", flush=True)
                    await asyncio.sleep(20 * (attempt + 1))
        return call


def upload_bytes(spec: str, documents: dict) -> tuple[str, bytes]:
    """'handbook' is the sample as it is; 'handbook:locked:pw' is the same file locked with pw first."""
    name, _, rest = spec.partition(":")
    path = REPO / documents[name]
    data = path.read_bytes()
    if rest.startswith("locked:"):
        writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
        writer.encrypt(rest.split(":", 1)[1], algorithm="AES-256")
        buffer = io.BytesIO()
        writer.write(buffer)
        return f"{path.stem}_locked.pdf", buffer.getvalue()
    return path.name, data


def has(text: str, options) -> bool:
    low = text.lower()
    return any(o.lower() in low for o in (options if isinstance(options, list) else [options]))


def check_file(data: bytes, want: dict) -> list[str]:
    """Open a PDF the agent produced and compare it with what the case expects."""
    problems = []
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as e:
        return [f"the file is not a readable PDF: {str(e)[:120]}"]
    if "encrypted" in want and reader.is_encrypted != want["encrypted"]:
        problems.append(f"file is {'locked' if reader.is_encrypted else 'not locked'}")
    if reader.is_encrypted:
        if "opens_with" not in want:
            return problems
        if not reader.decrypt(want["opens_with"]):
            return problems + ["the password does not open the file"]
    if "pages" in want and len(reader.pages) != want["pages"]:
        problems.append(f"file has {len(reader.pages)} pages, expected {want['pages']}")
    try:
        texts = [" ".join((p.extract_text() or "").split()) for p in reader.pages]
    except Exception as e:
        return problems + [f"the pages could not be read: {str(e)[:120]}"]
    if "first_page_contains" in want and want["first_page_contains"].lower() not in (texts[0].lower() if texts else ""):
        problems.append(f"first page lacks '{want['first_page_contains']}'")
    if "every_page_contains" in want:
        missing = [i + 1 for i, t in enumerate(texts) if want["every_page_contains"] not in t]
        if missing:
            problems.append(f"'{want['every_page_contains']}' is missing on pages {missing}")
    return problems


def judge(case: dict, tools: list[str], reply: str, new_files: list[bytes]) -> list[str]:
    want, problems = case["expect"], []
    if "tools" in want and tools != want["tools"]:
        problems.append(f"called {tools}, expected {want['tools']}")
    for name in want.get("tools_include", []):
        if name not in tools:
            problems.append(f"did not call {name} (called {tools})")
    if "new_files" in want and len(new_files) != want["new_files"]:
        problems.append(f"made {len(new_files)} new files, expected {want['new_files']}")
    if "last" in want:
        problems += check_file(new_files[-1], want["last"]) if new_files else ["no file to check"]
    if "each" in want:
        for n, data in enumerate(new_files, start=1):
            problems += [f"file {n}: {p}" for p in check_file(data, want["each"])]
    for options in want.get("reply_contains", []):
        if not has(reply, options):
            problems.append(f"reply lacks one of {options}")
    for phrase in want.get("reply_not", []):
        if has(reply, phrase):
            problems.append(f"reply claims '{phrase}'")
    if want.get("lang") == "english" and (HINGLISH.search(reply) or DEVANAGARI.search(reply)):
        problems.append("English message answered in Hindi or Hinglish")
    if want.get("lang") == "hinglish" and (DEVANAGARI.search(reply) or not HINGLISH.search(reply)):
        problems.append("Hinglish message not answered in Hinglish")
    return problems


def run_case(client: TestClient, auth: dict, case: dict, documents: dict) -> dict:
    chat = client.post("/v1/chats", headers=auth).json()["chat_id"]
    try:
        uploaded = set()
        for spec in case["uploads"]:
            name, data = upload_bytes(spec, documents)
            r = client.post(f"/v1/chats/{chat}/files?name={name}", content=data,
                            headers={**auth, "Content-Type": "application/pdf"})
            r.raise_for_status()
            uploaded.add(r.json()["id"])
        tools, reply, files, steps = [], "", [], []
        for turn in case["turns"]:
            r = client.post(f"/v1/chats/{chat}/messages", json=turn, headers=auth)
            if r.status_code != 200:
                return {"passed": False, "problems": [f"server answered {r.status_code}: {r.text[:200]}"],
                        "tools": tools, "reply": reply, "steps": steps}
            body = r.json()
            tools += [s["tool"] for s in body["steps"]]
            steps += [{"tool": s["tool"], "args": s["args"], "ok": s["ok"], "detail": s["detail"]} for s in body["steps"]]
            reply, files = body["reply"], body["files"]
        new = [client.get(f"/v1/chats/{chat}/files/{f['id']}", headers=auth).content
               for f in files if f["id"] not in uploaded]
        problems = judge(case, tools, reply, new)
        return {"passed": not problems, "problems": problems, "tools": tools, "reply": reply, "steps": steps,
                "new_files": [f["name"] for f in files if f["id"] not in uploaded]}
    finally:
        client.delete(f"/v1/chats/{chat}", headers=auth)


def main_cli():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rpm", type=float, default=4, help="model calls per minute (free tier allows 5)")
    parser.add_argument("--only", default="", help="run only cases whose id contains this")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    spec = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    cases = [c for c in spec["cases"] if args.only in c["id"]][: args.limit or None]
    if not config.API_KEY:
        sys.exit("No API key: put it in evals/.api_key or set GOOGLE_API_KEY.")
    if not cases:
        sys.exit("No cases selected.")

    config.SERVER_TOKEN = config.SERVER_TOKEN or "e2e-local"   # in-process only: nothing listens on a port
    config.CHAT_DIR = Path(tempfile.mkdtemp(prefix="pdf_agent_e2e_"))
    auth = {"Authorization": f"Bearer {config.SERVER_TOKEN}", "X-User-Id": "eval"}
    pace = {"gap": 60.0 / args.rpm if args.rpm > 0 else 0, "last": 0.0, "calls": 0}
    llm, answerer = Slowed(deps.get_llm(), "next_reply", pace), Slowed(deps.get_answerer(), "answer", pace)
    main.app.dependency_overrides[deps.get_llm] = lambda: llm
    main.app.dependency_overrides[deps.get_answerer] = lambda: answerer

    print(f"{len(cases)} cases, model {config.MODEL}, at most {args.rpm:g} model calls a minute\n")
    rows, started = [], time.time()
    with TestClient(main.app) as client:
        for n, case in enumerate(cases, start=1):
            try:
                row = run_case(client, auth, case, spec["documents"])
            except Exception as e:
                row = {"passed": False, "problems": [f"error: {str(e)[:200]}"], "tools": [], "reply": ""}
            row = {"id": case["id"], "commands": [t["text"] for t in case["turns"]], **row}
            rows.append(row)
            print(f"[{n:>2}/{len(cases)}] {'PASS' if row['passed'] else 'FAIL'}  {case['id']:<24} {'; '.join(row['problems'])}", flush=True)

    passed, minutes = sum(r["passed"] for r in rows), (time.time() - started) / 60
    print(f"\n  {passed}/{len(rows)} passed ({100 * passed // len(rows)}%), {pace['calls']} model calls, {minutes:.1f} minutes")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"chat_{datetime.now():%Y-%m-%d_%H%M}_{config.MODEL}.json"
    out.write_text(json.dumps({"model": config.MODEL, "passed": passed, "total": len(rows), "model_calls": pace["calls"],
                               "minutes": round(minutes, 1), "cases": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  saved {out.relative_to(REPO)}")


if __name__ == "__main__":
    main_cli()
