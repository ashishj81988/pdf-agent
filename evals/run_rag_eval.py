#!/usr/bin/env python3
"""Measure question answering over a PDF (the server's RAG pipeline) on the sample PDFs.

It runs the same code the server runs (server/app/rag.py), so use the server's
Python environment:

    cd server && source .venv/bin/activate
    python ../evals/run_rag_eval.py                 all cases, about 8 minutes on the free tier
    python ../evals/run_rag_eval.py --limit 3       a quick look
    python ../evals/run_rag_eval.py --top-k 2       fewer passages per question
    python ../evals/run_rag_eval.py --selfcheck     test the judge itself: no key, no network

A RAG answer can fail in two places, so they are scored apart:

    retrieval   was a passage from the right page among those given to the model?
    answer      given its passages, did the model state the fact, cite the right page,
                and say "not in the document" when it is not there?
"""
import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

from app import config, rag  # noqa: E402

CASES_FILE = Path(__file__).resolve().parent / "rag_cases.json"
RESULTS = Path(__file__).resolve().parent / "results"
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
OTHER_SCRIPT = re.compile(r"[\u0600-\u06FF\u0980-\u0DFF]")  # Arabic/Urdu and other Indic scripts
# Words that show a Latin-letter answer is Hinglish and not English. None of them is an English word.
HINGLISH = re.compile(r"\b(hai|hain|hota|hoti|hote|hoga|hogi|milta|milti|aati|aata|jata|jati|ka|ki|ke|ko|mein|nahi|tak|karna|padta)\b", re.I)


def contains(text: str, wanted) -> bool:
    """A string must appear; a list means any one of its strings. Short words match whole words only."""
    options = wanted if isinstance(wanted, list) else [wanted]
    low = text.lower()
    for option in options:
        o = option.lower()
        if re.fullmatch(r"[a-z0-9]{1,3}", o):
            if re.search(rf"(?<![a-z0-9]){re.escape(o)}(?![a-z0-9])", low):
                return True
        elif o in low:
            return True
    return False


def judge(case: dict, answer: rag.Answer, hits: list[rag.Hit]) -> dict:
    """Returns the checks that apply to this case, each True or False, and the reasons for any failure."""
    checks, reasons = {}, []
    answerable = case.get("found", True)
    retrieved = [h.chunk.page for h in hits]

    if answerable:
        expected = case["pages"]
        checks["retrieval_top1"] = retrieved[0] in expected
        checks["retrieval"] = any(p in expected for p in retrieved)
        if not checks["retrieval"]:
            reasons.append(f"page {expected} was not retrieved (got {retrieved})")
        missing = [w for w in case.get("must_contain", []) if not contains(answer.text, w)]
        banned = [w for w in case.get("must_not_contain", []) if contains(answer.text, w)]
        checks["answer"] = answer.found and not missing and not banned
        if not answer.found:
            reasons.append("said the document does not have the answer")
        if missing:
            reasons.append(f"answer lacks {missing}")
        if banned:
            reasons.append(f"answer contains {banned}")
        checks["citation"] = any(p in expected for p in answer.pages)
        if not checks["citation"]:
            reasons.append(f"cited {answer.pages}, expected {expected}")
    else:
        checks["refusal"] = not answer.found and not answer.pages
        if answer.found:
            reasons.append("answered a question the document does not answer")

    hindi_question = bool(DEVANAGARI.search(case["question"]))
    checks["language"] = (bool(DEVANAGARI.search(answer.text)) == hindi_question
                          and not OTHER_SCRIPT.search(answer.text))
    if not checks["language"]:
        reasons.append("answer is not in the script of the question")
    elif case.get("lang") == "hinglish" and not HINGLISH.search(answer.text):
        # Same script, wrong language: an English answer to a Hinglish question.
        checks["language"] = False
        reasons.append("Hinglish question answered in English")

    return {"checks": checks, "passed": all(v for k, v in checks.items() if k != "retrieval_top1"), "reasons": reasons}


class Throttle:
    """The free tier allows a few requests a minute; space the calls instead of hitting the limit."""

    def __init__(self, per_minute: float):
        self.gap = 60.0 / per_minute if per_minute > 0 else 0
        self.last = 0.0

    async def wait(self):
        delay = self.last + self.gap - time.time()
        if delay > 0:
            await asyncio.sleep(delay)
        self.last = time.time()


async def with_retry(make_call, tries: int = 4):
    for attempt in range(tries):
        try:
            return await make_call()
        except Exception as e:
            busy = any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded"))
            if not busy or attempt == tries - 1:
                raise
            wait = 20 * (attempt + 1)
            print(f"      busy, waiting {wait}s: {str(e)[:80]}")
            await asyncio.sleep(wait)


def summarize(rows: list[dict]) -> dict:
    def rate(key):
        values = [r["checks"][key] for r in rows if key in r.get("checks", {})]
        return {"passed": sum(values), "of": len(values)} if values else None

    summary = {key: rate(key) for key in ("retrieval_top1", "retrieval", "answer", "citation", "refusal", "language")}
    summary["overall"] = {"passed": sum(r["passed"] for r in rows), "of": len(rows)}
    return summary


def print_summary(summary: dict):
    labels = {
        "retrieval_top1": "Right page is the closest passage", "retrieval": "Right page among the passages",
        "answer": "Answer states the fact", "citation": "Cites the right page",
        "refusal": "Says so when the PDF has no answer", "language": "Answers in the question's script",
        "overall": "Cases passed",
    }
    print()
    for key, label in labels.items():
        if summary.get(key):
            s = summary[key]
            print(f"  {label:<38} {s['passed']:>2}/{s['of']:<2}  {100 * s['passed'] / s['of']:.0f}%")


async def run(args):
    spec = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    cases = [c for c in spec["cases"] if not args.only or args.only in c["id"]][: args.limit or None]
    if not config.API_KEY:
        sys.exit("No API key: put it in evals/.api_key or set GOOGLE_API_KEY.")

    embedder = rag.GeminiEmbedder(config.API_KEY, args.embed_model, config.EMBED_DIMENSIONS)
    answerer = rag.GeminiAnswerer(config.API_KEY, args.model)
    throttle = Throttle(args.rpm)
    store = rag.DocumentStore()
    started = time.time()

    docs = {}
    for name in sorted({c["doc"] for c in cases}):
        path = REPO / spec["documents"][name]
        await throttle.wait()
        docs[name], _ = await with_retry(lambda: rag.index_pdf(store, embedder, path.name, path.read_bytes()))
        print(f"indexed {path.name}: {docs[name].pages} pages, {len(docs[name].chunks)} chunks")

    rows, tokens_in, tokens_out = [], 0, 0
    for i, case in enumerate(cases, start=1):
        await throttle.wait()
        row = {"id": case["id"], "question": case["question"]}
        try:
            answer, hits = await with_retry(lambda: rag.ask(docs[case["doc"]], embedder, answerer, case["question"], args.top_k))
            row.update(judge(case, answer, hits), answer=answer.text, found=answer.found, cited=answer.pages, raw=answer.raw,
                       retrieved=[{"page": h.chunk.page, "score": round(h.score, 3)} for h in hits])
            tokens_in += answer.tokens_in
            tokens_out += answer.tokens_out
        except Exception as e:
            row.update(checks={}, passed=False, reasons=[f"error: {str(e)[:200]}"], error=True)
        rows.append(row)
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"[{i:>2}/{len(cases)}] {mark}  {case['id']:<24} {'; '.join(row['reasons'])}")

    summary = summarize(rows)
    print_summary(summary)
    minutes = (time.time() - started) / 60
    print(f"\n  {tokens_in} tokens in, {tokens_out} out, {minutes:.1f} minutes")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"rag_{datetime.now():%Y-%m-%d_%H%M}_{args.model}_k{args.top_k}.json"
    out.write_text(json.dumps({
        "model": args.model, "embed_model": args.embed_model, "top_k": args.top_k,
        "chunk_chars": config.RAG_CHUNK_CHARS, "chunk_overlap": config.RAG_CHUNK_OVERLAP,
        "summary": summary, "tokens_in": tokens_in, "tokens_out": tokens_out,
        "minutes": round(minutes, 1), "cases": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  saved {out.relative_to(REPO)}")


def rejudge(path: str):
    """When the judge gets stricter, an old score must be measured again or it cannot be compared."""
    cases = {c["id"]: c for c in json.loads(CASES_FILE.read_text(encoding="utf-8"))["cases"]}
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for old in saved["cases"]:
        if old["id"] not in cases or old.get("error"):
            continue
        hits = [rag.Hit(rag.Chunk(r["page"], ""), r["score"]) for r in old["retrieved"]]
        row = judge(cases[old["id"]], rag.Answer(old["answer"], old["found"], old["cited"]), hits)
        rows.append(row)
        if not row["passed"]:
            print(f"FAIL  {old['id']:<24} {'; '.join(row['reasons'])}")
    print_summary(summarize(rows))


def selfcheck():
    """Feed the judge answers that are right by construction, then wrong by construction.
    If the first set does not all pass, or the second does not all fail, the judge is broken."""
    spec = json.loads(CASES_FILE.read_text(encoding="utf-8"))

    def first(wanted):
        return wanted[0] if isinstance(wanted, list) else wanted

    right = wrong = 0
    for case in spec["cases"]:
        hindi = bool(DEVANAGARI.search(case["question"]))
        if case.get("found", True):
            text = ("उत्तर: " if hindi else "It is ") + ", ".join(first(w) for w in case["must_contain"])
            text += " hai" if case.get("lang") == "hinglish" else ""
            hits = [rag.Hit(rag.Chunk(case["pages"][0], "x"), 0.9), rag.Hit(rag.Chunk(99, "y"), 0.1)]
            good = rag.Answer(text, True, [case["pages"][0]])
            bad = rag.Answer("PINEAPPLE", True, [99])
        else:
            hits = [rag.Hit(rag.Chunk(1, "x"), 0.2)]
            good = rag.Answer("यह दस्तावेज़ में नहीं है।" if hindi else "The document does not say.", False, [])
            bad = rag.Answer("It is 42.", True, [1])
        right += judge(case, good, hits)["passed"]
        wrong += judge(case, bad, hits)["passed"]
    total = len(spec["cases"])
    print(f"right answers that pass: {right}/{total}   wrong answers that pass: {wrong}/{total}")
    sys.exit(0 if (right == total and wrong == 0) else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=config.MODEL)
    parser.add_argument("--embed-model", default=config.EMBED_MODEL)
    parser.add_argument("--top-k", type=int, default=config.RAG_TOP_K)
    parser.add_argument("--rpm", type=float, default=4, help="model calls per minute (free tier allows 5)")
    parser.add_argument("--only", default="", help="run only cases whose id contains this")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--rejudge", metavar="FILE", help="score a saved run again with the current judge: no model calls")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    elif args.rejudge:
        rejudge(args.rejudge)
    else:
        asyncio.run(run(args))
