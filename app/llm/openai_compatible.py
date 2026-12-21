"""OpenAI, Groq, Ollama and NVIDIA, which all offer the OpenAI Chat Completions API.

The final answer comes as a call to a `final_answer` tool, with the answer as its arguments.
Calling tools is the one way to get structured output that all of these providers support, and the
reviewers need tools anyway.
"""

import json
import logging
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import openai
from anthropic import transform_schema
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from app.config import Settings
from app.llm.base import Message, ModelClient, ModelError, Stop, ToolCall, Turn
from app.llm.pricing import PriceList, Tokens

logger = logging.getLogger(__name__)

FINAL_ANSWER = "final_answer"
_FINISH = (
    f"\n\nWhen you are done, give your final answer by calling the {FINAL_ANSWER} tool, once. Do "
    "not write the answer as text."
)
# A model that thinks out loud may put this before its answer.
_THINKING = re.compile(r"^\s*<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```[\w-]*\s*\n(.*)\n```$", re.DOTALL)
# Non-streaming, so the whole answer has to arrive within this.
_TIMEOUT_SECONDS = 900


@dataclass(frozen=True, slots=True)
class Preset:
    label: str
    base_url: str
    needs_key: bool
    # Newer OpenAI models refuse max_tokens. Ollama and NVIDIA only know max_tokens.
    max_tokens_field: str
    # Whether tool_choice can name the tool to call. Where it cannot, or not on every model, only
    # the final_answer tool is offered when the answer is due, and an answer in text is accepted.
    names_tool: bool


PRESETS = {
    "openai": Preset("OpenAI", "https://api.openai.com/v1", True, "max_completion_tokens", True),
    "groq": Preset("Groq", "https://api.groq.com/openai/v1", True, "max_completion_tokens", True),
    "ollama": Preset("Ollama", "http://localhost:11434/v1", False, "max_tokens", False),
    "nvidia": Preset("NVIDIA", "https://integrate.api.nvidia.com/v1", True, "max_tokens", False),
}


def connect(settings: Settings, prices: PriceList) -> "OpenAICompatibleClient":
    provider = settings.llm_provider
    key = settings.llm_api_key
    # Everything is given here, so that OPENAI_* variables meant for something else are not used.
    sdk = AsyncOpenAI(
        # Ollama ignores the key, but the SDK wants one.
        api_key=key.get_secret_value() if key else "unused",
        base_url=settings.llm_base_url or PRESETS[provider].base_url,
        max_retries=5,
        timeout=_TIMEOUT_SECONDS,
    )
    if provider != "openai":
        # Read from OPENAI_ORG_ID and OPENAI_PROJECT_ID, and of no use to anyone else.
        sdk.organization = None
        sdk.project = None
    return OpenAICompatibleClient(
        provider, sdk, prices, max_output_tokens=settings.max_output_tokens
    )


class OpenAICompatibleClient(ModelClient):
    def __init__(
        self,
        provider: str,
        sdk: AsyncOpenAI,
        prices: PriceList,
        *,
        max_output_tokens: int | None = None,
    ) -> None:
        """Without `max_output_tokens`, no limit is sent and the provider's own applies. Many
        models refuse a limit above their own."""
        super().__init__(prices)
        self.provider = provider
        self.sdk = sdk
        self._preset = PRESETS[provider]
        self.label = self._preset.label
        self._max_output_tokens = max_output_tokens

    @property
    def base_url(self) -> str:
        return str(self.sdk.base_url).rstrip("/")

    async def close(self) -> None:
        await self.sdk.close()

    def first_messages(self, content: list[dict[str, Any]]) -> list[Message]:
        # One string: some models take nothing else. Prompt caching happens by itself, if at all.
        return [{"role": "user", "content": "\n\n".join(block["text"] for block in content)}]

    async def call(
        self,
        *,
        model: str,
        effort: str,
        system: str,
        tools: list[dict[str, Any]],
        messages: list[Message],
        output_type: type[BaseModel],
        max_tokens: int | None,
        allow_tools: bool,
        on_output: Callable[[], None] | None,
    ) -> Turn:
        """`effort` is for Claude only. Other models think as much as they do by default."""
        answer = _answer_tool(output_type)
        offered = [*(_function(tool) for tool in tools), answer] if allow_tools else [answer]
        request: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system + _FINISH}, *messages],
            "tools": offered,
        }
        if len(offered) == 1 and self._preset.names_tool:
            request["tool_choice"] = {"type": "function", "function": {"name": FINAL_ANSWER}}
        if self._max_output_tokens is not None:
            limit = min(max_tokens or self._max_output_tokens, self._max_output_tokens)
            request[self._preset.max_tokens_field] = limit
        try:
            response = await self.sdk.chat.completions.create(**request)
        except openai.OpenAIError as error:
            raise ModelError(self._explain(error, model)) from error
        if on_output is not None:
            on_output()
        return self._turn(response, model)

    def tool_results(
        self, calls: list[ToolCall], outcomes: list[tuple[str, bool]], note: str | None
    ) -> list[Message]:
        messages: list[Message] = [
            {"role": "tool", "tool_call_id": call.id, "content": f"Error: {text}" if bad else text}
            for call, (text, bad) in zip(calls, outcomes, strict=True)
        ]
        if note:
            messages.append({"role": "user", "content": note})
        return messages

    def correction(self, turn: Turn, problem: str) -> list[Message] | None:
        request = (
            f"Your final answer cannot be used. {problem}\n"
            f"Call {FINAL_ANSWER} again with a corrected answer."
        )
        answer = next((call for call in turn.tool_calls if call.name == FINAL_ANSWER), None)
        if answer is None:
            # It answered in text.
            return [{"role": "user", "content": request}]
        # Every call needs a reply, also those that came with the answer and were not run.
        return [
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": f"Error: {request}"
                if call is answer
                else "Not run, because it came with your final answer.",
            }
            for call in turn.tool_calls
        ]

    async def preflight(self, model: str) -> None:
        try:
            offered = {item.id async for item in self.sdk.models.list()}
        except openai.NotFoundError:
            return  # This provider does not list its models.
        except openai.OpenAIError as error:
            raise ModelError(self._explain(error, model)) from error
        if model not in offered and f"{model}:latest" not in offered:
            raise ModelError(f"{self.label} does not offer the model {model}.{self._pull(model)}")

    def _turn(self, response: ChatCompletion, model: str) -> Turn:
        if not response.choices:
            raise ModelError(f"{self.label} sent back no answer.")
        choice = response.choices[0]
        message = choice.message
        calls: list[ToolCall] = []
        sent: list[dict[str, Any]] = []
        raw_arguments: dict[str, str] = {}
        for item in message.tool_calls or []:
            if item.type != "function":
                continue
            raw = item.function.arguments or "{}"
            # Some servers leave out the id, which the reply has to name.
            call_id = item.id or f"call_{secrets.token_hex(6)}"
            calls.append(ToolCall(call_id, item.function.name, _parse(raw)))
            raw_arguments[call_id] = raw
            sent.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": item.function.name, "arguments": raw},
                }
            )
        # Only what every provider accepts back. Extras such as `reasoning` are left out.
        assistant: Message = {"role": "assistant", "content": message.content or ""}
        if sent:
            assistant["tool_calls"] = sent

        stop: Stop = "other"
        text = ""
        detail = None
        answer = next((call for call in calls if call.name == FINAL_ANSWER), None)
        if choice.finish_reason == "length":
            stop = "max_tokens"
        elif answer is not None:
            stop, text = "answer", raw_arguments[answer.id]
        elif calls:
            # Ollama says "stop" even when it calls tools.
            stop = "tool_use"
        elif message.refusal or choice.finish_reason == "content_filter":
            stop = "refusal"
            reason = f": {message.refusal}" if message.refusal else " (content filter)."
            detail = f"{self.label} declined the request{reason}"
        elif choice.finish_reason == "stop":
            stop, text = "answer", _clean(message.content or "")
        return Turn(
            model=response.model or model,
            stop=stop,
            stop_reason=choice.finish_reason,
            messages=[assistant],
            tokens=self._tokens(response, model),
            text=text,
            tool_calls=calls,
            detail=detail,
        )

    def _tokens(self, response: ChatCompletion, model: str) -> list[Tokens]:
        usage = response.usage
        if usage is None:
            logger.warning("%s did not say how many tokens a call used", self.label)
            return []
        details = usage.prompt_tokens_details
        cached = (details.cached_tokens or 0) if details else 0
        written = (getattr(details, "cache_write_tokens", None) or 0) if details else 0
        return [
            Tokens(
                model=response.model or model,
                input=max(0, usage.prompt_tokens - cached - written),
                output=usage.completion_tokens,
                cache_read=cached,
                cache_write=written,
            )
        ]

    def _explain(self, error: openai.OpenAIError, model: str) -> str:
        label = self.label
        match error:
            case openai.AuthenticationError() | openai.PermissionDeniedError():
                return f"The {label} API rejected the API key in LLM_API_KEY."
            case openai.RateLimitError():
                return f"The {label} API rate limit was reached. Try again later."
            case openai.NotFoundError():
                return (
                    f"{label} at {self.base_url} does not know the model {model}, or the URL is "
                    f"wrong ({error.message}).{self._pull(model)}"
                )
            case openai.APIStatusError():
                return f"The {label} API returned an error ({error.status_code}): {error.message}"
            case openai.APITimeoutError():
                return f"{label} did not answer within {_TIMEOUT_SECONDS} seconds."
            case openai.APIConnectionError():
                running = " Is Ollama running?" if self.provider == "ollama" else ""
                return f"Could not reach {label} at {self.base_url}.{running}"
            case _:
                return f"The {label} API call failed: {error}"

    def _pull(self, model: str) -> str:
        return f" Run `ollama pull {model}` first." if self.provider == "ollama" else ""


def _answer_tool(output_type: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": FINAL_ANSWER,
            "description": "Give your final answer. Call this once, when you are done.",
            "parameters": _inline(transform_schema(output_type)),
        },
    }


def _function(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": _inline(tool["input_schema"]),
        },
    }


def _inline(schema: dict[str, Any]) -> dict[str, Any]:
    """Replace each $ref with what it points to, since not every provider follows them."""
    definitions = schema.get("$defs", {})

    def walk(node: Any, seen: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [walk(item, seen) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = node["$ref"].removeprefix("#/$defs/")
            if name in seen:
                raise ValueError(f"{name} refers to itself, which cannot be written out.")
            rest = {key: value for key, value in node.items() if key != "$ref"}
            return {**walk(definitions[name], seen | {name}), **walk(rest, seen)}
        return {key: walk(value, seen) for key, value in node.items() if key != "$defs"}

    return walk(schema, frozenset())


def _parse(arguments: str) -> object:
    """Arguments that are not JSON are passed on as they are, so the tool says what is wrong."""
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return arguments


def _clean(text: str) -> str:
    text = _THINKING.sub("", text).strip()
    fenced = _FENCE.match(text)
    return fenced.group(1) if fenced else text
