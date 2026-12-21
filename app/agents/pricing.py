"""Turn token usage into dollars."""

from dataclasses import dataclass

from anthropic.types.beta import BetaUsage


@dataclass(frozen=True, slots=True)
class Price:
    """Dollars per million tokens."""

    input: float
    output: float
    cache_read: float

    @property
    def cache_write(self) -> float:
        return self.input * 1.25  # 5-minute cache, the only kind used here


_PRICES = {
    "claude-opus-5-5": Price(input=4, output=20, cache_read=0.20),
    "claude-opus-5": Price(input=5, output=25, cache_read=0.50),
    "claude-opus-4-8": Price(input=5, output=25, cache_read=0.50),
    "claude-sonnet-5-5": Price(input=2, output=10, cache_read=0.10),
}
# For models not listed. High on purpose, so the cost limit triggers early and not late.
_UNKNOWN = Price(input=10, output=50, cache_read=1)


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, model: str, usage: BetaUsage) -> None:
        # With a fallback, each attempt is billed at its own model's price and listed separately.
        attempts = [
            (item.model, item)
            for item in usage.iterations or []
            if item.type in {"message", "fallback_message"}
        ] or [(model, usage)]
        for name, item in attempts:
            price = _PRICES.get(name, _UNKNOWN)
            cache_read = item.cache_read_input_tokens or 0
            cache_write = item.cache_creation_input_tokens or 0
            self.input_tokens += item.input_tokens
            self.output_tokens += item.output_tokens
            self.cache_read_tokens += cache_read
            self.cache_write_tokens += cache_write
            self.cost_usd += (
                item.input_tokens * price.input
                + item.output_tokens * price.output
                + cache_read * price.cache_read
                + cache_write * price.cache_write
            ) / 1_000_000
