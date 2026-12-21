from app.context.languages.base import LanguageAdapter
from app.context.languages.javascript import JavaScriptAdapter
from app.context.languages.python import PythonAdapter

# To support another language, write an adapter and add it here.
ADAPTERS: tuple[LanguageAdapter, ...] = (PythonAdapter(), JavaScriptAdapter())


def adapter_for(path: str) -> LanguageAdapter | None:
    return next((adapter for adapter in ADAPTERS if adapter.handles(path)), None)
