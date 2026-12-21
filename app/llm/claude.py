"""Claude, through the Anthropic SDK.

Message history is append-only. Opus 5.5 ties its thinking blocks to the exact conversation that
produced them, so earlier messages must never be edited, reordered or dropped.
"""

from collections.abc import Callable
from typing import Any

import anthropic
from anthropic import AsyncAnthropic, transform_schema
from anthropic.types.beta import BetaMessage, BetaUsage
from pydantic import BaseModel

from app.config import Settings
from app.llm.base import Message, ModelClient, ModelError, ToolCall, Turn
from app.llm.pricing import PriceList, Tokens

# When the security classifier declines a request, the API retries it on another model.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_MAX_TOKENS = 64_000

NO_CREDENTIALS = (
    "No Claude API credentials were found. Run `ant auth login`, or set LLM_API_KEY in .env."
)


def connect(settings: Settings, prices: PriceList) -> "ClaudeClient":
    """Without a key, uses the `ant auth login` sign-in or the process environment."""
    key = settings.llm_api_key or settings.anthropic_api_key
    try:
        # A review is many calls in a row, so a short overload should not throw it away.
        sdk = AsyncAnthropic(
            api_key=key.get_secret_value() if key else None,
            base_url=settings.llm_base_url,
            max_retries=5,
        )
    except anthropic.CredentialsError as error:
        # A sign-in exists but cannot be used.
        raise ModelError(NO_CREDENTIALS) from error
    return ClaudeClient(sdk, prices)


class ClaudeClient(ModelClient):
    provider = "anthropic"
    label = "Claude"

    def __init__(self, sdk: AsyncAnthropic, prices: PriceList) -> None:
        super().__init__(prices)
        self.sdk = sdk

    async def close(self) -> None:
        await self.sdk.close()

    def first_messages(self, content: list[dict[str, Any]]) -> list[Message]:
        return [{"role": "user", "content": content}]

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
        try:
            message = await self._stream(
                model=model,
                effort=effort,
                system=system,
                tools=tools,
                messages=messages,
                output_type=output_type,
                max_tokens=max_tokens or DEFAULT_MAX_TOKENS,
                allow_tools=allow_tools,
                on_output=on_output,
            )
        except anthropic.AnthropicError as error:
            raise ModelError(_explain(error)) from error
        except TypeError as error:
            # The SDK raises this when it finds no credentials at all.
            if "authentication" not in str(error).lower():
                raise
            raise ModelError(NO_CREDENTIALS) from error
        return _turn(message)

    def tool_results(
        self, calls: list[ToolCall], outcomes: list[tuple[str, bool]], note: str | None
    ) -> list[Message]:
        content: list[dict[str, Any]] = [
            {"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": is_error}
            for call, (text, is_error) in zip(calls, outcomes, strict=True)
        ]
        if note:
            content.append({"type": "text", "text": note})
        return [{"role": "user", "content": content}]

    def correction(self, turn: Turn, problem: str) -> list[Message] | None:
        # The answer format is enforced by the API, so a bad answer is not worth paying for twice.
        return None

    async def preflight(self, model: str) -> None:
        try:
            await self.sdk.models.retrieve(model)
        except (anthropic.CredentialsError, anthropic.AuthenticationError, TypeError) as error:
            raise ModelError(NO_CREDENTIALS) from error
        except anthropic.AnthropicError as error:
            raise ModelError(f"The Claude API is not usable: {error}") from error

    async def _stream(
        self,
        *,
        model: str,
        effort: str,
        system: str,
        tools: list[dict[str, Any]],
        messages: list[Message],
        output_type: type[BaseModel],
        max_tokens: int,
        allow_tools: bool,
        on_output: Callable[[], None] | None,
    ) -> BetaMessage:
        async with self.sdk.beta.messages.stream(
            model=model,
            max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            output_config={
                "effort": effort,
                "format": {"type": "json_schema", "schema": transform_schema(output_type)},
            },
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            **(
                {"tools": tools, "tool_choice": {"type": "auto" if allow_tools else "none"}}
                if tools
                else {}
            ),
            messages=messages,
            # Moves forward with the conversation, so each turn re-reads the earlier ones cheaply.
            cache_control={"type": "ephemeral"},
            betas=[_FALLBACK_BETA],
            fallbacks="default",
        ) as stream:
            async for event in stream:
                if event.type == "content_block_start" and on_output is not None:
                    on_output()
            return await stream.get_final_message()


def _turn(message: BetaMessage) -> Turn:
    turn = Turn(
        model=message.model,
        stop="other",
        stop_reason=message.stop_reason,
        # The response content as plain data, unchanged, to send back and to store.
        messages=[
            {"role": "assistant", "content": [b.to_dict(mode="json") for b in message.content]}
        ],
        tokens=_tokens(message.model, message.usage),
    )
    match message.stop_reason:
        case "end_turn":
            turn.stop = "answer"
            turn.text = "".join(block.text for block in message.content if block.type == "text")
        case "tool_use":
            turn.stop = "tool_use"
            turn.tool_calls = [
                ToolCall(block.id, block.name, block.input)
                for block in message.content
                if block.type == "tool_use"
            ]
        case "refusal":
            turn.stop = "refusal"
            category = message.stop_details.category if message.stop_details else None
            turn.detail = f"Claude declined the request (category: {category or 'not given'})."
        case "max_tokens":
            turn.stop = "max_tokens"
    return turn


def _tokens(model: str, usage: BetaUsage) -> list[Tokens]:
    # With a fallback, each attempt is listed separately, with its own model.
    attempts = [
        (item.model, item)
        for item in usage.iterations or []
        if item.type in {"message", "fallback_message"}
    ] or [(model, usage)]
    return [
        Tokens(
            model=name,
            input=item.input_tokens,
            output=item.output_tokens,
            cache_read=item.cache_read_input_tokens or 0,
            cache_write=item.cache_creation_input_tokens or 0,
        )
        for name, item in attempts
    ]


def _explain(error: anthropic.AnthropicError) -> str:
    match error:
        case anthropic.CredentialsError():
            return NO_CREDENTIALS
        case anthropic.AuthenticationError() | anthropic.PermissionDeniedError():
            return "The Claude API rejected the credentials."
        case anthropic.RateLimitError():
            return "The Claude API rate limit was reached. Try again later."
        case anthropic.APIStatusError():
            return f"The Claude API returned an error ({error.status_code}): {error.message}"
        case anthropic.APIConnectionError():
            return "Could not reach the Claude API."
        case _:
            return f"The Claude API call failed: {error}"
