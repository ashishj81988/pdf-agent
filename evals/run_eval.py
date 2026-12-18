#!/usr/bin/env python3
"""Measure how often the PDF Agent picks the right tools.

For every case in test_cases.json this sends the same system prompt, tool list
and message the app sends, lets the model call tools against a fake executor
(no PDF is touched), and compares the calls with the expected ones.

    export GEMINI_API_KEY=...          # or put the key in evals/.api_key
    python3 run_eval.py                # all cases
    python3 run_eval.py --only search  # cases whose id or category contains "search"
    python3 run_eval.py --limit 5      # first 5 cases, to try it out

Only the Python standard library is used, so there is nothing to install.
"""
import argparse
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import export_spec

HERE = Path(__file__).resolve().parent
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_STEPS = 8  # same limit as runAgentLoop in PdfAgent.kt
DEFAULT_OPTIONAL = ["get_pdf_info"]  # an extra page-count lookup is never wrong


# --------------------------------------------------------------------------- model

def to_gemini_schema(schema):
    """Mirror FirebaseAgentLlm.toSchema: keep type, description, enum, items, properties, required."""
    out = {"type": schema["type"].upper()}
    if schema.get("description"):
        out["description"] = schema["description"]
    if schema.get("enum"):
        out["enum"] = schema["enum"]
    if schema["type"] == "array":
        out["items"] = to_gemini_schema(schema["items"])
    if schema["type"] == "object":
        out["properties"] = {k: to_gemini_schema(v) for k, v in schema.get("properties", {}).items()}
        out["required"] = schema.get("required", [])
    return out


def ssl_context():
    """Certificate checking stays on; this only makes sure Python can find the root certificates.

    Python from python.org on macOS ships without them, which fails every https call with
    CERTIFICATE_VERIFY_FAILED. Use certifi when it is installed, otherwise the system bundle.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    context = ssl.create_default_context()
    if not context.get_ca_certs():
        for bundle in ("/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem"):
            if os.path.exists(bundle):
                context.load_verify_locations(cafile=bundle)
                break
    return context


class Gemini:
    def __init__(self, model, api_key, rpm):
        self.ssl = ssl_context()
        self.url = API.format(model=model)
        self.key = api_key
        self.gap = 60.0 / rpm if rpm > 0 else 0.0
        self.last = 0.0
        self.requests = 0

    def send(self, system_prompt, tools, contents):
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "tools": [{"functionDeclarations": [
                {"name": t["name"], "description": t["description"], "parameters": to_gemini_schema(t["parameters"])}
                for t in tools
            ]}],
            "generationConfig": {"temperature": 0},
        }
        data = json.dumps(body).encode("utf-8")
        for attempt in range(6):
            wait = self.gap - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)  # stay under the plan's requests-per-minute limit
            self.last = time.time()
            self.requests += 1
            request = urllib.request.Request(
                self.url, data=data, headers={"Content-Type": "application/json", "x-goog-api-key": self.key}
            )
            try:
                with urllib.request.urlopen(request, timeout=90, context=self.ssl) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                text = e.read().decode("utf-8", "replace")
                if e.code in (429, 500, 503) and attempt < 5:
                    m = re.search(r"retry in ([0-9.]+)s", text) or re.search(r'"retryDelay":\s*"([0-9.]+)s"', text)
                    pause = float(m.group(1)) + 2 if m else 20 * (attempt + 1)
                    if "per day" in text.lower() or "perday" in text.lower():
                        raise SystemExit("Daily request quota is used up. Results so far are saved; run again tomorrow.")
                    print(f"    (HTTP {e.code}, waiting {pause:.0f}s)", flush=True)
                    time.sleep(pause)
                    continue
                raise SystemExit(f"Gemini API error {e.code}: {text[:600]}")
            except (urllib.error.URLError, TimeoutError) as e:
                if "CERTIFICATE_VERIFY_FAILED" in str(e):  # retrying cannot fix a missing certificate store
                    raise SystemExit(
                        "Python cannot verify https certificates on this machine.\n"
                        "Fix: run  python3 -m pip install certifi  and start the eval again."
                    )
                if attempt < 5:
                    print(f"    (network problem: {e}, retrying)", flush=True)
                    time.sleep(10)
                    continue
                raise SystemExit(f"Network error: {e}")


# ------------------------------------------------------------------- fake executor

class FakeWorkspace:
    """Answers tool calls the way PdfToolExecutor would, without touching a PDF."""

    def __init__(self, case):
        self.pages = case.get("pages", 10)
        # The phone's PDFs: name -> words that are "written inside". find_pdfs matches names and
        # search_in_pdfs matches this text, like the real tools, so the model sees consistent results.
        self.library = case.get("library", DEFAULT_LIBRARY)
        self.text = {}  # file id -> text
        self.files = {}
        for entry in case.get("files", ["input (report.pdf)"]):
            m = re.match(r"(\S+) \((.+)\)$", entry)
            if m:
                self.files[m.group(1)] = m.group(2)
        self.outputs = 0

    def describe(self):
        return ", ".join(f"{i} ({n})" for i, n in self.files.items()) or "none"

    def _out(self, name):
        self.outputs += 1
        file_id = f"out_{self.outputs}"
        self.files[file_id] = name
        return file_id

    def run(self, name, args):
        try:
            return {"ok": True, "result": self._run(name, args or {})}
        except ValueError as e:
            return {"ok": False, "error": str(e)}

    def _file(self, args):
        file_id = args.get("file")
        if file_id not in self.files:
            raise ValueError(f"No file with id '{file_id}'. Available ids: {', '.join(self.files) or 'none'}")
        return file_id

    def _run(self, name, args):
        if name == "get_pdf_info":
            f = self._file(args)
            return {"file": f, "name": self.files[f], "pages": self.pages}
        if name == "split_pdf":
            self._file(args)
            ranges = args.get("ranges") or []
            if not ranges:
                raise ValueError("'ranges' needs at least one {from,to}.")
            for r in ranges:
                a, b = int(r.get("from", 0)), int(r.get("to", r.get("from", 0)))
                if a < 1 or b > self.pages or a > b:
                    raise ValueError(f"Range {a}-{b} is not valid. The PDF has {self.pages} pages (1 to {self.pages}).")
            return {"files": [self._out(f"pages_{i + 1}.pdf") for i in range(len(ranges))], "source_pages": self.pages}
        if name == "merge_pdfs":
            ids = args.get("files") or []
            if len(ids) < 2:
                raise ValueError("merge_pdfs needs at least two file ids.")
            for i in ids:
                self._file({"file": i})
            return {"file": self._out("merged.pdf")}
        if name == "compress_pdf":
            self._file(args)
            if args.get("level") not in (None, "low", "recommended", "extreme"):
                raise ValueError("'level' must be low, recommended or extreme.")
            return {"file": self._out("compressed.pdf"), "original_bytes": 2400000, "new_bytes": 900000}
        if name == "add_watermark":
            self._file(args)
            if not str(args.get("text", "")).strip():
                raise ValueError("'text' is required and cannot be empty.")
            return {"file": self._out("watermarked.pdf")}
        if name in ("lock_pdf", "unlock_pdf"):
            self._file(args)
            return {"file": self._out("locked.pdf" if name == "lock_pdf" else "unlocked.pdf")}
        if name == "pdf_to_images":
            self._file(args)
            return {"images_saved": self.pages, "location": "Pictures/PDF Suite"}
        if name == "find_pdfs":
            words = [w for w in str(args.get("query") or "").lower().replace(",", " ").split() if len(w) >= 2]
            files = []
            for pdf, text in self.library.items():
                if words and not any(w in pdf.lower() for w in words):
                    continue
                file_id = next((i for i, n in self.files.items() if n == pdf and i.startswith("pdf_")), None)
                if file_id is None:
                    file_id = f"pdf_{1 + sum(1 for i in self.files if i.startswith('pdf_'))}"
                    self.files[file_id] = pdf
                    self.text[file_id] = text
                files.append({"file": file_id, "name": pdf, "folder": "/Download", "size_kb": 180})
            return {"pdfs_on_device": len(self.library), "matched": len(files), "returned": len(files), "files": files}
        if name == "search_in_pdfs":
            ids = args.get("files") or []
            if not ids:
                raise ValueError("'files' needs at least one file id.")
            results = []
            for i in ids:
                if i not in self.files:
                    results.append({"file": i, "status": "error", "detail": "unknown file id"})
                elif " ".join(str(args.get("text", "")).lower().split()) in self.text.get(i, ""):
                    results.append({"file": i, "name": self.files[i], "status": "found", "pages": [1], "matches": 2, "pages_searched": 3})
                else:
                    results.append({"file": i, "name": self.files[i], "status": "not_found", "pages_searched": 3})
            return {"searched_for": str(args.get("text", "")).lower(),
                    "files_with_match": sum(r["status"] == "found" for r in results), "results": results}
        if name == "open_pdf":
            f = self._file(args)
            return {"file": f, "name": self.files[f], "sent_to_viewer": True}
        raise ValueError(f"Unknown tool '{name}'.")


# ------------------------------------------------------------------------ checking

DEFAULT_LIBRARY = {
    "Resume_Ashish_2025.pdf": "resume senior android developer kotlin jetpack compose 10 years experience",
    "Interview_questions_android.pdf": "interview questions for an android developer role activity lifecycle coroutines",
    "Insurance_LIC_policy_2024.pdf": "term insurance policy number premium sum assured nominee",
    "Invoice_March_2026.pdf": "tax invoice amount gst total due",
}

OTHER_SCRIPTS = re.compile(r"[\u0900-\u097F\u0600-\u06FF]+")  # Devanagari, Arabic/Urdu

MISSING = object()


def matches(expected, actual):
    """True if an argument the model sent satisfies what the case expects."""
    if isinstance(expected, dict):
        if "$contains" in expected:
            return isinstance(actual, str) and expected["$contains"].lower() in actual.lower()
        if "$any_word" in expected:
            return isinstance(actual, str) and any(w.lower() in actual.lower() for w in expected["$any_word"])
        if "$one_of" in expected:
            return any((o is None and actual is MISSING) or (o is not None and matches(o, actual)) for o in expected["$one_of"])
        if "$includes" in expected:
            return isinstance(actual, list) and all(x in actual for x in expected["$includes"])
        if "$nonempty" in expected:
            return isinstance(actual, (list, str)) and len(actual) > 0
        return isinstance(actual, dict) and all(matches(v, actual.get(k, MISSING)) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(matches(e, a) for e, a in zip(expected, actual))
    if isinstance(expected, str):
        return isinstance(actual, str) and expected.strip().lower() == actual.strip().lower()
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and float(expected) == float(actual)
    return expected == actual


def judge(case, calls, reply):
    """Returns (passed, reason). calls is the list of (tool, args) the model made, in order."""
    expected = case.get("expect", [])
    wanted = [step["tool"] for step in expected]
    optional = [t for t in case.get("optional", DEFAULT_OPTIONAL) if t not in wanted]
    relevant = [(name, args) for name, args in calls if name not in optional]
    got = [name for name, _ in relevant]
    if got != wanted:
        return False, f"tools: expected {wanted or 'none'}, got {got or 'none'}"
    for step, (name, args) in zip(expected, relevant):
        for key, value in step.get("args", {}).items():
            if not matches(value, args.get(key, MISSING)):
                shown = "missing" if key not in args else json.dumps(args[key], ensure_ascii=False)
                return False, f"{name}.{key}: expected {json.dumps(value, ensure_ascii=False)}, got {shown}"
    # The reply must use the script the user typed in. A Latin-letter command (English or Hinglish)
    # answered in Devanagari or Arabic letters is a wrong answer even when the tool calls are right.
    if not OTHER_SCRIPTS.search(case["command"]):
        stray = OTHER_SCRIPTS.search(reply or "")
        if stray:
            return False, f"reply is not in the user's script (found '{stray.group(0)}')"
    for pattern in case.get("reply_not", []):
        if re.search(pattern, reply or "", re.IGNORECASE):
            return False, f"reply claims something it did not do (matched '{pattern}')"
    return True, ""


# ---------------------------------------------------------------------------- run

def run_case(model, system_prompt, tools, case):
    workspace = FakeWorkspace(case)
    message = f"Workspace files: {workspace.describe()}\n\nUser command: {case['command']}"  # as PdfAgent.run builds it
    contents = [{"role": "user", "parts": [{"text": message}]}]
    calls, reply = [], ""
    while True:
        response = model.send(system_prompt, tools, contents)
        candidates = response.get("candidates") or [{}]
        content = candidates[0].get("content") or {"role": "model", "parts": []}
        parts = content.get("parts") or []
        function_calls = [p["functionCall"] for p in parts if "functionCall" in p]
        reply = " ".join(p["text"] for p in parts if "text" in p and not p.get("thought")).strip() or reply
        if not function_calls:
            return calls, reply, None
        if len(calls) + len(function_calls) > MAX_STEPS:
            return calls, reply, f"stopped: more than {MAX_STEPS} tool calls"
        contents.append(content)  # sent back unchanged so any thought signatures stay intact
        results = []
        for call in function_calls:
            args = call.get("args") or {}
            calls.append((call["name"], args))
            results.append({"functionResponse": {"name": call["name"], "response": workspace.run(call["name"], args)}})
        contents.append({"role": "user", "parts": results})


def load_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    key_file = HERE / ".api_key"
    if not key and key_file.exists():
        key = key_file.read_text().strip()
    if not key:
        raise SystemExit("No API key. Set GEMINI_API_KEY, or save the key in evals/.api_key (that file is git-ignored).")
    return key


def main():
    parser = argparse.ArgumentParser(description="Evaluate the PDF Agent's tool choices.")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="model name, as in FirebaseAgentLlm.MODEL_NAME")
    parser.add_argument("--rpm", type=float, default=5, help="requests per minute to stay under (0 = no limit)")
    parser.add_argument("--only", help="run cases whose id or category contains this text")
    parser.add_argument("--limit", type=int, help="run at most this many cases")
    parser.add_argument("--rejudge", metavar="RESULT_FILE",
                        help="re-check a saved run with the current rules, without calling the model")
    args = parser.parse_args()

    cases = json.loads((HERE / "test_cases.json").read_text(encoding="utf-8"))
    if args.rejudge:
        return rejudge(Path(args.rejudge), {c["id"]: c for c in cases})
    tools, system_prompt = export_spec.export()  # always evaluate what the app ships
    if args.only:
        cases = [c for c in cases if args.only in c["id"] or args.only in c["category"]]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit("No cases selected.")

    model = Gemini(args.model, load_key(), args.rpm)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    out_path = HERE / "results" / f"{stamp}_{args.model}.json"
    out_path.parent.mkdir(exist_ok=True)
    print(f"{len(cases)} cases, model {args.model}, at most {args.rpm:g} requests/minute\n")

    records, started = [], time.time()
    for n, case in enumerate(cases, start=1):
        t0 = time.time()
        calls, reply, problem = run_case(model, system_prompt, tools, case)
        passed, reason = (False, problem) if problem else judge(case, calls, reply)
        records.append({
            "id": case["id"], "category": case["category"], "command": case["command"], "passed": passed,
            "reason": reason, "calls": [{"tool": t, "args": a} for t, a in calls], "reply": reply,
            "seconds": round(time.time() - t0, 1),
        })
        print(f"[{n:>2}/{len(cases)}] {'PASS' if passed else 'FAIL'}  {case['id']:<12} {case['command'][:60]}", flush=True)
        if not passed:
            print(f"         {reason}", flush=True)
        summary = summarize(records)
        out_path.write_text(json.dumps({  # saved after every case, so a stopped run keeps its results
            "model": args.model, "started": stamp, "requests": model.requests,
            "minutes": round((time.time() - started) / 60, 1), "summary": summary, "cases": records,
        }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "-" * 44)
    for category, (ok, total) in summary["by_category"].items():
        print(f"{category:<14} {ok:>2}/{total:<2}  {100 * ok // total:>3}%")
    print("-" * 44)
    print(f"{'TOTAL':<14} {summary['passed']:>2}/{summary['total']:<2}  {summary['percent']:>3}%")
    print(f"\n{model.requests} requests in {(time.time() - started) / 60:.1f} minutes. Saved to {out_path.relative_to(HERE)}")


def rejudge(path, cases_by_id):
    """Apply today's judging rules to the calls and replies a past run saved."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for old in saved["cases"]:
        case = cases_by_id.get(old["id"])
        if case is None:
            continue
        calls = [(c["tool"], c["args"]) for c in old["calls"]]
        passed, reason = judge(case, calls, old["reply"])
        records.append({**old, "passed": passed, "reason": reason})
        if passed != old["passed"]:
            print(f"{'now PASS' if passed else 'now FAIL'}  {old['id']:<12} {reason}")
    summary = summarize(records)
    print(f"{path.name}: was {saved['summary']['passed']}/{saved['summary']['total']}, "
          f"with the current rules {summary['passed']}/{summary['total']} ({summary['percent']}%)")


def summarize(records):
    by_category = {}
    for r in records:
        ok, total = by_category.get(r["category"], (0, 0))
        by_category[r["category"]] = (ok + int(r["passed"]), total + 1)
    passed = sum(r["passed"] for r in records)
    return {"passed": passed, "total": len(records), "percent": round(100 * passed / len(records)), "by_category": by_category}


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Results so far are saved in evals/results/.")
