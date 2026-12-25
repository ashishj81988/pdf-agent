"""The model client. The rest of the server only knows the Llm interface, so tests use a fake."""
from dataclasses import dataclass, field
from typing import Protocol

from google import genai
from google.genai import types


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class Reply:
    text: str | None
    tool_calls: list[ToolCall]
    content: object  # the model's turn, kept as the provider returned it so it can go back into the history
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cached: int = 0  # the part of tokens_in the provider had cached, billed at a lower price


@dataclass
class Conversation:
    """What the model needs on every call. The history is the provider's own content objects."""
    system_prompt: str
    tools: list[dict]
    history: list = field(default_factory=list)


class Llm(Protocol):
    async def next_reply(self, conversation: Conversation) -> Reply: ...
    def user_text(self, text: str) -> object: ...
    def tool_results(self, results: list[tuple[str, dict]]) -> object: ...


class GeminiLlm:
    def __init__(self, api_key: str, model: str):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def user_text(self, text: str):
        return types.Content(role="user", parts=[types.Part(text=text)])

    def tool_results(self, results: list[tuple[str, dict]]):
        return types.Content(
            role="user",
            parts=[types.Part.from_function_response(name=name, response=payload) for name, payload in results],
        )

    async def next_reply(self, conversation: Conversation) -> Reply:
        config = types.GenerateContentConfig(
            system_instruction=conversation.system_prompt,
            temperature=0,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(
                    name=t["name"], description=t["description"], parameters_json_schema=t["parameters"]
                ) for t in conversation.tools
            ])],
        )
        response = await self.client.aio.models.generate_content(
            model=self.model, contents=conversation.history, config=config
        )
        content = response.candidates[0].content if response.candidates else None
        parts = (content.parts if content and content.parts else [])
        calls = [ToolCall(p.function_call.name, dict(p.function_call.args or {})) for p in parts if p.function_call]
        text = " ".join(p.text for p in parts if p.text and not getattr(p, "thought", False)).strip() or None
        usage = response.usage_metadata
        return Reply(
            text=text, tool_calls=calls,
            content=content or types.Content(role="model", parts=[types.Part(text=text or "")]),
            tokens_in=(usage.prompt_token_count or 0) if usage else 0,
            tokens_out=(usage.candidates_token_count or 0) if usage else 0,
            tokens_cached=(usage.cached_content_token_count or 0) if usage else 0,
        )
