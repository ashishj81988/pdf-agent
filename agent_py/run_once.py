#!/usr/bin/env python3
"""Run one command through the agent and print every step: a trace in the terminal.

    python3 run_once.py "interview wali pdf me android developer likha hai kya"
    python3 run_once.py --input samples/Interview_questions_android.pdf "last page nikalo"

This is what `adk web` shows in its Trace tab, and what tools such as Langfuse
record in production: each model call, each tool call with its arguments and
result, the token counts, and how long it all took.
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_env():
    """Read pdf_agent/.env (KEY=value lines) without needing another library."""
    env = HERE / "pdf_agent" / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                if value.strip():
                    os.environ.setdefault(key.strip(), value.strip().strip('"'))


async def run(command: str):
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    from pdf_agent.agent import root_agent

    runner = InMemoryRunner(agent=root_agent, app_name="pdf_agent")
    session = await runner.session_service.create_session(app_name="pdf_agent", user_id="dev")
    message = types.Content(role="user", parts=[types.Part(text=command)])

    started, tokens_in, tokens_out, step = time.time(), 0, 0, 0
    print(f"USER   {command}\n")
    async for event in runner.run_async(user_id="dev", session_id=session.id, new_message=message):
        usage = event.usage_metadata
        if usage:
            tokens_in += usage.prompt_token_count or 0
            tokens_out += usage.candidates_token_count or 0
        for part in (event.content.parts if event.content and event.content.parts else []):
            if part.function_call:
                step += 1
                print(f"CALL {step} {part.function_call.name}({json.dumps(dict(part.function_call.args or {}), ensure_ascii=False)})")
            elif part.function_response:
                print(f"  -> {json.dumps(part.function_response.response, ensure_ascii=False)[:300]}")
            elif part.text and event.is_final_response():
                print(f"\nAGENT  {part.text.strip()}")
    print(f"\n{step} tool calls, {tokens_in} tokens in, {tokens_out} tokens out, {time.time() - started:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Run one command through the PDF agent and print the trace.")
    parser.add_argument("command")
    parser.add_argument("--input", help="a PDF that becomes the file id 'input'")
    args = parser.parse_args()
    load_env()
    if args.input:
        os.environ["PDF_AGENT_INPUT"] = str(Path(args.input).resolve())
    shared = HERE.parent / "evals" / ".api_key"
    if not os.environ.get("GOOGLE_API_KEY") and shared.exists() and shared.read_text().strip():
        os.environ["GOOGLE_API_KEY"] = shared.read_text().strip()
    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit("No API key. Paste your Gemini key into evals/.api_key (or set GOOGLE_API_KEY in pdf_agent/.env).")
    sys.path.insert(0, str(HERE))
    asyncio.run(run(args.command))


if __name__ == "__main__":
    main()
