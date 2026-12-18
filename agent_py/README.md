# PDF Agent in Python (Google ADK)

The same agent as the Android app, written the way most AI engineering jobs write
agents: Python, an agent framework, tools as plain functions, runnable on a laptop
or a server.

## The same five parts, in both versions

| Part | Android app (Kotlin) | Here (Python) |
|---|---|---|
| System prompt | `PdfAgent.SYSTEM_PROMPT` | `evals/system_prompt.txt`, exported from the Kotlin |
| Tool definitions | `PdfAgentTools.kt` | `evals/tools.json`, exported from the Kotlin |
| Tool code | `PdfToolExecutor.kt` (PDFBox) | `pdf_agent/tools.py` (pypdf) |
| Agent loop | `runAgentLoop` in `PdfAgent.kt`, written by hand | Google ADK does it |
| Model client | `FirebaseAgentLlm.kt` | Google ADK does it |

The framework replaces the loop and the model client. The prompt, the tool
descriptions and the tool code are still yours to write, and they decide how good
the agent is.

## Set up (once)

```
cd agent_py
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp pdf_agent/.env.example pdf_agent/.env     # then put your Gemini key in GOOGLE_API_KEY
python3 make_samples.py                      # three made-up PDFs in samples/
```

## Run

```
python3 -m unittest discover -s tests -v     # the tools, no key needed

python3 run_once.py "interview wali pdf me android developer likha hai kya"
python3 run_once.py --input samples/Interview_questions_android.pdf "last page nikalo"

adk web                                      # chat UI at http://localhost:8000 with a Trace tab
```

`run_once.py` prints a trace: every tool call with its arguments and result, the
token counts and the time. `adk web` shows the same thing in a browser.

## Settings (`pdf_agent/.env`)

| Variable | Meaning |
|---|---|
| `GOOGLE_API_KEY` | Gemini API key from Google AI Studio |
| `PDF_AGENT_MODEL` | Model name, default `gemini-3.5-flash-lite` |
| `PDF_AGENT_INPUT` | A PDF that becomes the file id `input` |
| `PDF_AGENT_ROOT` | Folder `find_pdfs` searches, default `samples/` |
| `PDF_AGENT_PASSWORD` | Used by `lock_pdf` / `unlock_pdf`. The model never sees it |

## Differences from the app

- `pdf_to_images` answers "not available" here: rendering pages needs a native library.
- Passwords come from `PDF_AGENT_PASSWORD` in place of the app's dialog.
- `find_pdfs` searches one folder you choose, not a phone's storage.
- Output files go to `agent_py/workspace/`.
