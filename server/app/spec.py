"""The agent's system prompt and tool list, shared by the phone flow and the standalone chat."""
import json

from . import config


def load_spec() -> tuple[str, list[dict]]:
    """Read on every new conversation, so an edited prompt takes effect without a restart or an app release."""
    return (config.SYSTEM_PROMPT_FILE.read_text(encoding="utf-8"),
            json.loads(config.TOOLS_FILE.read_text(encoding="utf-8")))
