"""What the agent loop needs from a model provider.

Each provider keeps the conversation in its own message format. The loop only appends what the
provider hands it, so nothing is ever converted back and forth or lost on the way.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Literal, Self

from pydantic import BaseModel

from app.llm.pricing import Price, PriceList, Tokens

type Message = dict[str, Any]
# answer: the final answer is in `text`. tool_use: run `tool_calls` and call again.
type Stop = Literal["answer", "tool_use", "refusal", "max_tokens", "other"]


class ModelError(Exception):
    """A call that failed, with a message that can be shown to people as it is."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: object


@dataclass(slots=True)
class Turn:
    """One answer from the model."""

    model: str
    stop: Stop
    # As the provider gave it, to be stored.
    stop_reason: str | None
    # To be appended to the conversation.
    messages: list[Message]
    tokens: list[Tokens]
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Why the model declined, in a sentence.
    detail: str | None = None


class ModelClient(ABC):
    provider: str
    # The name to use in messages, such as "Claude" or "Groq".
    label: str

    def __init__(self, prices: PriceList) -> None:
        self._prices = prices

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    def price(self, model: str) -> Price:
        return self._prices(model)

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    def first_messages(self, content: list[dict[str, Any]]) -> list[Message]:
        """The opening user message. `content` is text blocks, which may carry `cache_control`."""

    @abstractmethod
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
        """Raises ModelError. Calls on_output once the answer starts to arrive."""

    @abstractmethod
    def tool_results(
        self, calls: list[ToolCall], outcomes: list[tuple[str, bool]], note: str | None
    ) -> list[Message]:
        """The reply to a turn that called tools. `outcomes` holds (text, is it an error)."""

    @abstractmethod
    def correction(self, turn: Turn, problem: str) -> list[Message] | None:
        """A reply asking the model to fix an unusable final answer, or None if it cannot."""

    @abstractmethod
    async def preflight(self, model: str) -> None:
        """A free call that raises ModelError if the model cannot be used."""
