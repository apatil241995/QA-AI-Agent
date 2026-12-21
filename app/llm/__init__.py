"""The model that runs the agents: Claude, or a model at OpenAI, Groq, Ollama or NVIDIA.

Which one is set in .env with LLM_PROVIDER, LLM_MODEL, LLM_API_KEY and LLM_BASE_URL.
"""

from app.config import Settings
from app.llm.base import Message, ModelClient, ModelError, ToolCall, Turn
from app.llm.pricing import CLAUDE_PRICES, PriceList, Tokens, Usage, price_list

__all__ = [
    "Message",
    "ModelClient",
    "ModelError",
    "Tokens",
    "ToolCall",
    "Turn",
    "Usage",
    "connect",
    "describe",
    "has_price",
    "prices",
]


def connect(settings: Settings) -> ModelClient:
    """Raises ModelError if the credentials cannot be used."""
    # Imported here, so that each SDK is only loaded when it is used.
    if settings.llm_provider == "anthropic":
        from app.llm import claude

        return claude.connect(settings, prices(settings))
    from app.llm import openai_compatible

    return openai_compatible.connect(settings, prices(settings))


def prices(settings: Settings) -> PriceList:
    return price_list(settings.llm_provider, settings.llm_input_price, settings.llm_output_price)


def has_price(settings: Settings) -> bool:
    """False when the cost is a deliberately high guess."""
    return (
        settings.llm_input_price is not None
        or settings.llm_provider == "ollama"
        or settings.model in CLAUDE_PRICES
    )


def describe(settings: Settings) -> str:
    """Which model, where. For people, without secrets."""
    where = f" at {settings.llm_base_url}" if settings.llm_base_url else ""
    if settings.llm_provider != "anthropic" and not where:
        from app.llm.openai_compatible import PRESETS

        where = f" at {PRESETS[settings.llm_provider].base_url}"
    return f"{settings.llm_provider} {settings.model}{where}"
