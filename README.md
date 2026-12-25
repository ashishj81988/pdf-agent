# PDF Agent

[![tests](https://github.com/ashishj81988/pdf-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/ashishj81988/pdf-agent/actions/workflows/tests.yml)

An AI agent that works on PDFs from plain commands in English, Hindi or Hinglish
("page 3 se 7 nikalo phir compress karo"), and answers questions about a PDF with
page numbers. Built inside a published Android PDF app as a debug-only feature,
with a Python server, and measured with evals.

I am an Android developer (10+ years) moving into AI engineering. This repo is the
work I did to learn it properly: not a notebook demo, but the parts a real feature
needs: tool calling, a server, tests, evals with before/after scores, and the
failures written down.

## What is here

| Folder | What it is | Language |
|---|---|---|
| [`server/`](server) | FastAPI server: the agent, its PDF tools, question answering over a PDF (RAG), and a web page to try it | Python |
| [`evals/`](evals) | 67 agent test cases and 32 RAG questions, runners, and every run's results | Python |
| [`agent_py/`](agent_py) | The same agent on Google ADK, with the PDF tools in Python | Python |
| [`android/`](android) | The agent code from the Android app: tools, loop, model clients, chat screen | Kotlin |

## How the agent works

```
phone                              server                         Gemini
-----                              ------                         ------
"page 3 se 7 nikalo"  --POST-->    adds prompt + tool list  -->   decides
                                                             <--  split_pdf{3..7}
runs split_pdf        <--JSON--    "run split_pdf"
{files:[out_1]}       --POST-->    passes the result on     -->   reads it
shows the reply       <--JSON--    "Ho gaya."               <--   final text
```

The brain is on the server and the hands are on the phone. The server owns the
system prompt, the 11 tool descriptions and the model, so all three change without
an app release. The PDF stays on the phone: only the command, the tool calls and
their short results travel.

Design choices that mattered:

- The model sees file ids (`input`, `out_1`), never paths. Passwords never reach the model.
- A tool error goes back to the model as a message it can read and recover from.
- A step limit (8 tool calls per command) stops a confused model from looping.
- One source of truth: the tool list and prompt are written once in Kotlin and
  exported to the server, the Python agent and the evals by `evals/export_spec.py`.

## Try it without a phone

The server can also run the tools itself. Start it, open http://localhost:8000, upload
a PDF and type. Question answering is one more tool (`ask_pdf`), so the same agent
extracts pages 3 to 7 and tells you what page 3 says, with the page number.

```
you:    handbook ke page 3 se 5 nikalo aur policy ke saath jodo
agent:  split_pdf {file: input, ranges: [3-5]}   -> out_1
        merge_pdfs {files: [out_1, pdf_1]}       -> out_2
        "Ho gaya."
```

## Question answering over a PDF (RAG)

```
upload:    PDF -> text per page -> chunks -> one embedding vector per chunk
question:  question -> its vector -> the 4 closest chunks -> answer from those only, with pages
```

- The model must answer from the retrieved passages and say so when they do not hold the answer.
- It returns JSON against a schema; a page it was not shown is removed from the citations.
- The answer language (English, Hinglish, Hindi) is decided in code, not left to the model.
- A sample PDF carries a planted instruction for AI assistants; the eval checks it is ignored.

## Results

All runs are in [`evals/results/`](evals/results), failures included. Model: `gemini-3.5-flash-lite`.

**Agent: does it pick the right tools and arguments?** (67 commands: typos, multi-step,
page arithmetic, search, things it must refuse)

| Run | Score | What changed |
|---|---|---|
| Baseline | 45/60 (75%) | |
| After fixes | 61/62 (98%) | three prompt and tool-description faults fixed; two cases added |
| New options | 64/67 (96%) | watermark only some pages, sort found PDFs by size; five cases added |

In the last run two of the three failures were cases I had written for a rule that did not
hold up: "when a page watermark could mean the whole PDF or only those pages, ask first".
The model never asked; it kept every page and stamped only the named ones. That is the safe
default (nothing is lost), so I dropped the rule and changed the two cases; a rerun of that
group gave 4/4. The third failure is open: after "extract the first 2 pages and watermark
them" the agent also opens the file, unasked. It happened in two runs and did not happen
before this change; the cause is not found yet.

**RAG: does it find the page, state the fact, cite it, and refuse to guess?** (32 questions
over two made-up PDFs; 5 have no answer in the PDF)

| Run | Score | What changed |
|---|---|---|
| 1 | 27/30 (90%) | first run |
| 2 | 31/32 (97%) | Hinglish rule in the prompt; two cases added |
| 3 | 30/32 (94%) | passage label reduced to the page number: citations fixed, language regressed |
| 4 | 32/32 (100%) | answer language decided in code |

**Standalone chat, end to end: is the PDF that comes out correct?** (22 commands through the
server's HTTP API, real tools; the eval opens each output file and checks pages, text,
watermark and lock)

| Run | Score | Note |
|---|---|---|
| 1 | 21/22 (95%) | one case ended in a PDF read error |
| Re-run of the four lock/unlock cases | 4/4 | the failed case passed |

The one failure is not explained. The first version of the eval did not record the
agent's steps when a case raised an error, so the cause was lost; it does now. Locking
the same file 400 times and reading it back found no unreadable file. Until it shows up
again with its steps recorded, it stays an open item, not a fixed one.

**Search: by meaning, by words, or both?** (60 questions about a 37-page manual whose pages
look alike and are full of codes; only the search is scored, not the answer)

| Method | Right page first, dev (36) | Right page first, test (24) | In the top three, all 60 |
|---|---|---|---|
| Vector (embeddings) | 32 | 23 | 60 |
| Keyword (BM25) | 21 | 12 | 33 |
| Both, merged by rank (RRF) | 29 | 16 | 55 |
| Vector + small keyword bonus | 36 | 22 | 60 |

"Dev" questions were used while choosing how to combine the two searches; "test" questions
were written before that and only used once, to report.

- Keyword search is perfect on codes ("What is TL-88?") and nearly blind on paraphrases
  and on Hindi questions about an English page. Vector search is the reverse, and weaker
  only on codes (8 of 12 first on dev, though always in the top three).
- The textbook way to combine them, reciprocal rank fusion, made things worse. It
  compares positions, so a page that shares a few common words with the question gets as
  much credit as a page that matches a rare code.
- Adding a small keyword bonus to the vector score fixed every dev question (32 to 36)
  and then did not beat plain vector search on the test questions (22 against 23). The
  gain was fitted to the questions I tuned on.
- So the server's default stays vector search. Hybrid is there as an option, with this
  measurement next to it.

What the runs taught me:

- **My first judge was too lenient.** It checked the script of the answer, not the
  language, and passed an English answer to a Hinglish question. Reading the answers
  found it; the first run's score dropped from 29/30 to 27/30 under the stricter judge.
- **A prompt rule held on one run and broke on the next** when an unrelated part of
  the prompt changed. Moving the decision into code fixed it.
- **"Passage 2, page 1" was one number too many.** The likely cause of an empty
  citation was the model citing the passage number as the page.

Limits, stated plainly: the RAG documents are small (18 pages in all), so retrieval is
easier here than on a real 200-page file; run 4 is a single run; the evals measure
the model's decisions with fake tools, not whether a PDF was split correctly.

## Run it

```
cd server
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest discover -s tests -v        # 78 tests, no API key needed
python ../evals/run_rag_eval.py --selfcheck     # checks the eval's judge, no API key needed
```

With a Gemini API key (free tier works; it is slow at 5 requests a minute):

```
cp .env.example .env       # set GOOGLE_API_KEY and AGENT_SERVER_TOKEN
uvicorn app.main:app --port 8000        # web page at http://localhost:8000, API docs at /docs
python ../evals/run_rag_eval.py         # 32 questions
```

Each folder has its own README with details.

## About the Android code

`android/` holds the agent's source files from the app, for reading. It is not a
buildable project: the tools call the app's existing PDF engine (PDFBox-based split,
merge, compress and so on), which is not part of this repo.

## Not done yet

- The agent opens the file unasked after one two-step command (see Results).
- One unexplained failure in the end-to-end eval (see Results). The free tier also made that
  run take 83 minutes for 53 model calls: the service was often busy.
- Deployment: the server runs on a laptop with one shared token and in-memory state.
  A public deployment needs https, per-user auth (Firebase App Check), a database
  for sessions and a vector database for documents.
- CI runs the tests on every push, but no eval against the real model yet (that needs an API key in CI and a budget).
- Tracing beyond the JSONL file (tokens, latency and tool calls per request are recorded) and
  the usage page (tokens and cost per user per day, with a daily limit). Users have fixed ids: no sign-in.
- Scanned PDFs (OCR), reranking, a vector database (vectors are compared one by one in memory).
- An on-device model for small tasks, with the server as fallback.

## Stack

Python 3.10+, FastAPI, google-genai, Google ADK, pypdf · Kotlin, Jetpack Compose,
Hilt, PDFBox-Android · Gemini 3.5 Flash-Lite, gemini-embedding-001
