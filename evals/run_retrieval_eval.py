#!/usr/bin/env python3
"""Compare ways of finding the right page: by meaning, by words, and two ways of combining them.

Only search is measured here, not the answer: for each of 36 questions about a 37-page
manual, where in the ranking does the page that answers it come?

    cd server && source .venv/bin/activate
    python ../evals/run_retrieval_eval.py --mode bm25      # words only: no API key, runs in a second
    python ../evals/run_retrieval_eval.py                  # all modes; two embedding requests, then cached

    vector   cosine similarity of embeddings
    bm25     keyword search
    rrf      both rankings merged by position (reciprocal rank fusion)
    hybrid   the cosine score plus a small bonus for matching words

Questions are split in two: "dev" was used while choosing how to combine the two searches,
"test" was written before that and is only used to report. A method that shines on dev and
not on test was fitted to the questions, not to the problem.

    hit@1   the right page is the top result
    hit@3   it is among the top three (the model reads the top few, so this is what matters most)
    MRR     mean of 1/rank: 1.0 if always first, 0.5 if always second
"""
import argparse
import asyncio
import json
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

from app import config, rag  # noqa: E402

CASES_FILE = Path(__file__).resolve().parent / "retrieval_cases.json"
RESULTS = Path(__file__).resolve().parent / "results"
CACHE = Path(__file__).resolve().parent / ".cache"   # git-ignored: embeddings, so re-runs need no API
MODES = ["vector", "bm25", "rrf", "hybrid"]
DEPTH = 10  # how far down the ranking to look for the right page


def rank_of(document: rag.Document, vector, question: str, mode: str, page: int) -> int | None:
    hits = document.search(vector, DEPTH, query_text=question, mode=mode)
    pages = [h.chunk.page for h in hits]
    return pages.index(page) + 1 if page in pages else None


async def embeddings(args, passages: list[str], questions: list[str]):
    """From the cache when it has every text, else from the API (two requests) and into the cache."""
    path = CACHE / f"retrieval_{args.embed_model}_{config.EMBED_DIMENSIONS}.json"
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing_p = [t for t in passages if "p:" + t not in cached]
    missing_q = [t for t in questions if "q:" + t not in cached]
    if missing_p or missing_q:
        if not config.API_KEY:
            sys.exit("No API key and the cache does not cover these texts. (--mode bm25 needs neither.)")
        embedder = rag.GeminiEmbedder(config.API_KEY, args.embed_model, config.EMBED_DIMENSIONS)
        if missing_p:
            for text, vector in zip(missing_p, await embedder.embed_documents(missing_p)):
                cached["p:" + text] = [round(x, 5) for x in vector]
        if missing_q:
            for text, vector in zip(missing_q, await embedder.embed_queries(missing_q)):
                cached["q:" + text] = [round(x, 5) for x in vector]
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
        print(f"embedded {len(missing_p)} passages and {len(missing_q)} questions; cached in {path.relative_to(REPO)}")
    return [cached["p:" + t] for t in passages], [cached["q:" + t] for t in questions]


def score(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {"hit@1": sum(r == 1 for r in ranks), "hit@3": sum(r is not None and r <= 3 for r in ranks),
            "mrr": round(sum(1 / r for r in ranks if r) / n, 3), "of": n}


async def run(args):
    spec = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    cases = spec["cases"]
    pages = rag.extract_pages((REPO / spec["document"]).read_bytes())
    chunks = rag.chunk_pages(pages)
    page_of = {}
    for number, text in enumerate(pages, start=1):
        m = re.match(r"Clause (WH-[\d.]+):", text)
        if m:
            page_of[m.group(1)] = number
    modes = MODES if args.mode == "all" else [args.mode]

    vectors, queries = [[0.0]] * len(chunks), [None] * len(cases)
    if modes != ["bm25"]:
        vectors, queries = await embeddings(args, [c.text for c in chunks], [c["question"] for c in cases])
    document = rag.Document(id="eval", name="manual", pages=len(pages), chunks=chunks, vectors=vectors)
    print(f"{len(pages)} pages, {len(chunks)} chunks, {len(cases)} questions\n")

    rows = []
    for case, vector in zip(cases, queries):
        page = page_of[case["clause"]]
        rows.append({"id": case["id"], "group": case["group"], "split": case.get("split", "dev"),
                     "question": case["question"], "page": page,
                     "rank": {mode: rank_of(document, vector, case["question"], mode, page) for mode in modes}})

    groups = ["code", "paraphrase", "other-language", "plain"]
    summary = {}
    for split in ("dev", "test"):
        part = [r for r in rows if r["split"] == split]
        if not part:
            continue
        summary[split] = {mode: {"all": score([r["rank"][mode] for r in part]),
                                 **{g: score([r["rank"][mode] for r in part if r["group"] == g]) for g in groups}}
                          for mode in modes}
        print(f"{split.upper()} ({len(part)} questions)")
        print(f"{'':<16}" + "".join(f"{mode:>24}" for mode in modes))
        print(f"{'':<16}" + "".join(f"{'hit@1  hit@3   MRR':>24}" for _ in modes))
        for g in groups + ["all"]:
            cells = ""
            for mode in modes:
                s = summary[split][mode][g]
                cells += f"{s['hit@1']:>10}/{s['of']:<3}{s['hit@3']:>3}/{s['of']:<3}{s['mrr']:>6.2f}"
            print(f"{g:<16}{cells}")
        print()

    for mode in modes:
        misses = [r for r in rows if not r["rank"][mode] or r["rank"][mode] > 3]
        print(f"{mode}: {len(misses)} of {len(rows)} not in the top three")
        for r in misses[:12] if mode != "bm25" else []:
            print(f"  {r['split']:<5}{r['id']:<22} page {r['page']:<3} ranks {r['rank']}  {r['question']}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"retrieval_{datetime.now():%Y-%m-%d_%H%M}_{'-'.join(modes)}.json"
    out.write_text(json.dumps({"embed_model": args.embed_model if modes != ["bm25"] else None,
                               "chunk_chars": config.RAG_CHUNK_CHARS, "summary": summary, "cases": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved {out.relative_to(REPO)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES + ["all"], default="all")
    parser.add_argument("--embed-model", default=config.EMBED_MODEL)
    asyncio.run(run(parser.parse_args()))
