"""The agent loop: call Claude, run the tools it asks for, repeat until it answers.

Message history is append-only. Opus 5.5 ties its thinking blocks to the exact conversation that
produced them, so earlier messages must never be edited, reordered or dropped.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
from anthropic import AsyncAnthropic, transform_schema
from anthropic.types.beta import BetaMessage
from pydantic import BaseModel, ValidationError

from app.agents.pricing import Usage
from app.schemas import RunStatus

logger = logging.getLogger(__name__)

# When the security classifier declines a request, the API retries it on another model.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Ask for the final answer at this share of the cost limit, so there is money left to write it.
_WRAP_UP_AT = 0.8
_WRAP_UP = (
    "The review budget is nearly used up. Give your final answer now, based on what you have "
    "already checked. Leave out anything you could not confirm."
)


class ToolRunner(Protocol):
    @property
    def definitions(self) -> list[dict[str, Any]]: ...

    async def run(self, name: str, arguments: object) -> tuple[str, bool]: ...


@dataclass(slots=True)
class Purse:
    """Money for one agent, or for several that spend it together."""

    limit_usd: float
    spent_usd: float = 0.0

    @property
    def nearly_empty(self) -> bool:
        return self.spent_usd >= self.limit_usd * _WRAP_UP_AT


@dataclass(frozen=True, slots=True)
class Limits:
    max_turns: int
    max_output_tokens: int
    purse: Purse


@dataclass(slots=True)
class AgentResult[T: BaseModel]:
    """What an agent run produced. `output` is set unless the run failed."""

    status: RunStatus = RunStatus.RUNNING
    output: T | None = None
    error: str | None = None
    model: str = ""
    turns: int = 0
    stop_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    messages: list[dict[str, Any]] = field(default_factory=list)


type OnTurn[T: BaseModel] = Callable[[AgentResult[T]], Awaitable[None]]


async def run_agent[T: BaseModel](
    client: AsyncAnthropic,
    *,
    model: str,
    effort: str,
    system: str,
    content: list[dict[str, Any]],
    tools: ToolRunner | None,
    output_type: type[T],
    limits: Limits,
    on_turn: OnTurn[T] | None = None,
    on_output: Callable[[], None] | None = None,
) -> AgentResult[T]:
    """Calls on_output whenever an answer starts to arrive, and on_turn when it is complete."""
    result = AgentResult[T](model=model, messages=[{"role": "user", "content": content}])
    wrapping_up = False
    while True:
        try:
            message = await _call(
                client,
                model=model,
                effort=effort,
                system=system,
                tools=tools.definitions if tools else [],
                messages=result.messages,
                output_type=output_type,
                max_tokens=limits.max_output_tokens,
                allow_tools=not wrapping_up,
                on_output=on_output,
            )
        except anthropic.AnthropicError as error:
            return _failed(result, _explain(error))
        except TypeError as error:
            # The SDK raises this when it finds no credentials at all.
            if "authentication" not in str(error).lower():
                raise
            return _failed(result, NO_CREDENTIALS)

        result.turns += 1
        result.model = message.model
        result.stop_reason = message.stop_reason
        before = result.usage.cost_usd
        result.usage.add(message.model, message.usage)
        limits.purse.spent_usd += result.usage.cost_usd - before
        result.messages.append({"role": "assistant", "content": _as_params(message)})
        if on_turn is not None:
            await on_turn(result)

        match message.stop_reason:
            case "end_turn":
                return _finish(result, message, output_type, limited=wrapping_up)
            case "tool_use" if tools is not None:
                if wrapping_up:
                    return _failed(result, "The agent kept calling tools after its limit.")
                results = await _run_tools(tools, message)
                wrapping_up = result.turns >= limits.max_turns - 1 or limits.purse.nearly_empty
                if wrapping_up:
                    results.append({"type": "text", "text": _WRAP_UP})
                result.messages.append({"role": "user", "content": results})
            case "refusal":
                category = message.stop_details.category if message.stop_details else None
                return _failed(
                    result, f"Claude declined the request (category: {category or 'not given'})."
                )
            case "max_tokens":
                return _failed(result, "The answer was cut off at the output token limit.")
            case other:
                return _failed(result, f"The model stopped unexpectedly ({other}).")


async def _call(
    client: AsyncAnthropic,
    *,
    model: str,
    effort: str,
    system: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    output_type: type[BaseModel],
    max_tokens: int,
    allow_tools: bool,
    on_output: Callable[[], None] | None,
) -> BetaMessage:
    async with client.beta.messages.stream(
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


async def _run_tools(tools: ToolRunner, message: BetaMessage) -> list[dict[str, Any]]:
    calls = [block for block in message.content if block.type == "tool_use"]

    async def run_one(name: str, arguments: object) -> tuple[str, bool]:
        try:
            return await tools.run(name, arguments)
        except Exception:
            # A bug in one tool should not end the review. The agent can try another way.
            logger.exception("Tool %s failed", name)
            return "The tool failed because of an internal error.", True

    outcomes = await asyncio.gather(*(run_one(call.name, call.input) for call in calls))
    return [
        {"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": is_error}
        for call, (text, is_error) in zip(calls, outcomes, strict=True)
    ]


def _finish[T: BaseModel](
    result: AgentResult[T], message: BetaMessage, output_type: type[T], *, limited: bool
) -> AgentResult[T]:
    text = "".join(block.text for block in message.content if block.type == "text")
    try:
        result.output = output_type.model_validate_json(text)
    except ValidationError as error:
        logger.warning("Unusable final answer: %s", error)
        return _failed(result, "The final answer did not have the expected format.")
    result.status = RunStatus.LIMITED if limited else RunStatus.COMPLETED
    if limited:
        result.error = "The agent reached its turn or cost limit and had to stop early."
    return result


def _failed[T: BaseModel](result: AgentResult[T], reason: str) -> AgentResult[T]:
    result.status = RunStatus.FAILED
    result.error = reason
    return result


def _as_params(message: BetaMessage) -> list[dict[str, Any]]:
    """The response content as plain data, unchanged, to send back and to store."""
    return [block.to_dict(mode="json") for block in message.content]


NO_CREDENTIALS = (
    "No Claude API credentials were found. Run `ant auth login`, or set ANTHROPIC_API_KEY in .env."
)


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
