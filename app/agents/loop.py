"""The agent loop: call the model, run the tools it asks for, repeat until it answers.

Message history is append-only, in the format of the provider: see app/llm.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from app.llm import ModelClient, ModelError, ToolCall, Turn, Usage
from app.schemas import RunStatus

logger = logging.getLogger(__name__)

# Ask for the final answer at this share of the cost limit, so there is money left to write it.
_WRAP_UP_AT = 0.8
_WRAP_UP = (
    "The review budget is nearly used up. Give your final answer now, based on what you have "
    "already checked. Leave out anything you could not confirm."
)
# How often a model may try again after giving an answer in the wrong format.
_MAX_CORRECTIONS = 2
_MAX_PROBLEMS_SHOWN = 10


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
    # None: the provider's default. See MAX_OUTPUT_TOKENS.
    max_output_tokens: int | None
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
    client: ModelClient,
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
    """`content` is text blocks. Calls on_output whenever an answer starts to arrive, and on_turn
    when it is complete."""
    result = AgentResult[T](model=model, messages=client.first_messages(content))
    wrapping_up = False
    corrections = 0
    while True:
        try:
            turn = await client.call(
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
        except ModelError as error:
            return _failed(result, str(error))

        result.turns += 1
        result.model = turn.model
        result.stop_reason = turn.stop_reason
        before = result.usage.cost_usd
        result.usage.add(turn.tokens, client.price)
        limits.purse.spent_usd += result.usage.cost_usd - before
        result.messages += turn.messages
        if on_turn is not None:
            await on_turn(result)

        match turn.stop:
            case "answer":
                problem = _read_answer(result, turn, output_type)
                if problem is None:
                    return _finish(result, limited=wrapping_up)
                fix = client.correction(turn, problem) if corrections < _MAX_CORRECTIONS else None
                if fix is None:
                    return _failed(result, "The final answer did not have the expected format.")
                corrections += 1
                result.messages += fix
            case "tool_use" if tools is not None:
                if wrapping_up:
                    return _failed(result, "The agent kept calling tools after its limit.")
                outcomes = await _run_tools(tools, turn.tool_calls)
                wrapping_up = result.turns >= limits.max_turns - 1 or limits.purse.nearly_empty
                note = _WRAP_UP if wrapping_up else None
                result.messages += client.tool_results(turn.tool_calls, outcomes, note)
            case "refusal":
                return _failed(result, turn.detail or "The model declined the request.")
            case "max_tokens":
                return _failed(result, "The answer was cut off at the output token limit.")
            case _:
                return _failed(result, f"The model stopped unexpectedly ({turn.stop_reason}).")


async def _run_tools(tools: ToolRunner, calls: list[ToolCall]) -> list[tuple[str, bool]]:
    async def run_one(name: str, arguments: object) -> tuple[str, bool]:
        try:
            return await tools.run(name, arguments)
        except Exception:
            # A bug in one tool should not end the review. The agent can try another way.
            logger.exception("Tool %s failed", name)
            return "The tool failed because of an internal error.", True

    return list(await asyncio.gather(*(run_one(call.name, call.arguments) for call in calls)))


def _read_answer[T: BaseModel](
    result: AgentResult[T], turn: Turn, output_type: type[T]
) -> str | None:
    """Stores the answer in the result, or says what is wrong with it."""
    try:
        result.output = output_type.model_validate_json(turn.text)
    except ValidationError as error:
        logger.warning("Unusable final answer: %s", error)
        return _problems(error)
    return None


def _problems(error: ValidationError) -> str:
    """What is wrong with an answer, without repeating the answer itself."""
    problems = [
        f"{'.'.join(map(str, item['loc'])) or 'answer'}: {item['msg']}"
        for item in error.errors()[:_MAX_PROBLEMS_SHOWN]
    ]
    more = error.error_count() - len(problems)
    return "; ".join(problems) + (f"; and {more} more" if more > 0 else "") + "."


def _finish[T: BaseModel](result: AgentResult[T], *, limited: bool) -> AgentResult[T]:
    result.status = RunStatus.LIMITED if limited else RunStatus.COMPLETED
    if limited:
        result.error = "The agent reached its turn or cost limit and had to stop early."
    return result


def _failed[T: BaseModel](result: AgentResult[T], reason: str) -> AgentResult[T]:
    result.status = RunStatus.FAILED
    result.error = reason
    return result
