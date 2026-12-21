"""Turn token counts into dollars."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Price:
    """Dollars per million tokens."""

    input: float
    output: float
    cache_read: float

    @property
    def cache_write(self) -> float:
        return self.input * 1.25  # Claude's 5-minute cache, the only kind used here


@dataclass(frozen=True, slots=True)
class Tokens:
    """What one attempt at a model call used."""

    model: str
    input: int
    output: int
    cache_read: int = 0
    cache_write: int = 0


type PriceList = Callable[[str], Price]

CLAUDE_PRICES = {
    "claude-opus-5-5": Price(input=4, output=20, cache_read=0.20),
    "claude-opus-5": Price(input=5, output=25, cache_read=0.50),
    "claude-opus-4-8": Price(input=5, output=25, cache_read=0.50),
    "claude-sonnet-5-5": Price(input=2, output=10, cache_read=0.10),
}
FREE = Price(input=0, output=0, cache_read=0)
# For models without a price. High on purpose, so the cost limit triggers early and not late.
UNKNOWN = Price(input=10, output=50, cache_read=1)


def price_list(
    provider: str, input_price: float | None = None, output_price: float | None = None
) -> PriceList:
    """Prices from the settings come first. Cached tokens cost as much as others there, since the
    discount differs from one provider to the next."""
    if input_price is not None and output_price is not None:
        given = Price(input=input_price, output=output_price, cache_read=input_price)
        return lambda model: given
    if provider == "ollama":
        return lambda model: FREE
    return lambda model: CLAUDE_PRICES.get(model, UNKNOWN)


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, attempts: Iterable[Tokens], prices: PriceList) -> None:
        # With a fallback, each attempt is billed at its own model's price.
        for item in attempts:
            price = prices(item.model)
            self.input_tokens += item.input
            self.output_tokens += item.output
            self.cache_read_tokens += item.cache_read
            self.cache_write_tokens += item.cache_write
            self.cost_usd += (
                item.input * price.input
                + item.output * price.output
                + item.cache_read * price.cache_read
                + item.cache_write * price.cache_write
            ) / 1_000_000
