"""The PDF Agent on Google ADK.

ADK supplies what PdfAgent.kt writes by hand in the app: the loop that sends the
conversation to the model, runs the tools it asks for, and sends the results back.
What stays ours is the system prompt, the tool list and the tools themselves.

    adk web          # from the agent_py/ folder: chat UI with a trace of every step
    adk run pdf_agent
"""
import os
from pathlib import Path

from google.adk.agents.llm_agent import Agent
from google.adk.agents.readonly_context import ReadonlyContext

from . import tools

# One git-ignored key file serves the evals, the server and this agent, so the key is pasted once.
_SHARED_KEY_FILE = Path(__file__).resolve().parents[2] / "evals" / ".api_key"
if not os.environ.get("GOOGLE_API_KEY") and _SHARED_KEY_FILE.exists() and _SHARED_KEY_FILE.read_text().strip():
    os.environ["GOOGLE_API_KEY"] = _SHARED_KEY_FILE.read_text().strip()

# One source of truth: the same prompt the app ships, exported from PdfAgent.kt.
SYSTEM_PROMPT = (Path(__file__).resolve().parents[2] / "evals" / "system_prompt.txt").read_text(encoding="utf-8")

DESKTOP_NOTE = """
This copy of the assistant runs on a computer, not on the phone: "the phone's storage"
means the configured search folder, and passwords come from the computer's settings.
"""


def instruction(context: ReadonlyContext) -> str:
    """Built for every model call, so the list of workspace files is always current.

    The app does the same job by starting each user message with "Workspace files: ...".
    """
    files = tools.files_of(context.state)
    listing = ", ".join(f"{file_id} ({Path(path).name})" for file_id, path in files.items()) or "none"
    return f"{SYSTEM_PROMPT}\n{DESKTOP_NOTE}\nWorkspace files: {listing}"


root_agent = Agent(
    name="pdf_agent",
    model=os.environ.get("PDF_AGENT_MODEL", "gemini-3.5-flash-lite"),
    description="Carries out PDF commands (split, merge, compress, lock, find, search) by calling tools.",
    instruction=instruction,
    tools=tools.ALL,
)
