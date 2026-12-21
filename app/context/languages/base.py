"""What every language adapter provides, and the plain data the indexer works with."""

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import PurePosixPath

from tree_sitter import Language, Node, Parser, Query, QueryCursor

from app.context.filters import skip_reason


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str
    kind: str
    path: str
    start_line: int
    end_line: int
    signature: str
    parent: str | None = None

    @property
    def qualified_name(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


@dataclass(frozen=True, slots=True)
class ImportedName:
    imported: str
    local: str


@dataclass(frozen=True, slots=True)
class Import:
    module: str
    line: int
    names: tuple[ImportedName, ...] = ()
    # Local name bound to the module as a whole, as in `import x as ns`.
    namespace: str | None = None
    star: bool = False
    # Whether other files can import these names from this file.
    reexport: bool = False


@dataclass(slots=True)
class FileIndex:
    path: str
    language: str
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[Import] = field(default_factory=list)
    default_export: str | None = None
    has_errors: bool = False


@dataclass(frozen=True)
class RepoFiles:
    """The paths that imports may resolve to, and a way to read config files among them."""

    paths: frozenset[str]
    read: Callable[[str], str | None]

    @cached_property
    def npm_packages(self) -> dict[str, str]:
        """Folder of each npm package that lives in this repository, by package name."""
        found: dict[str, str] = {}
        for path in sorted(self.paths):
            if PurePosixPath(path).name != "package.json" or skip_reason(path):
                continue
            try:
                name = json.loads(self.read(path) or "{}")["name"]
            except (ValueError, KeyError, TypeError, RecursionError):
                continue
            if isinstance(name, str):
                found.setdefault(name, str(PurePosixPath(path).parent))
        return found


class Grammar:
    """A tree-sitter language together with the query that finds what we index."""

    def __init__(self, language: Language, query: str) -> None:
        self.language = language
        self._query_source = query

    @cached_property
    def query(self) -> Query:
        return Query(self.language, self._query_source)

    def parse(self, source: bytes) -> Node:
        return Parser(self.language).parse(source).root_node

    def matches(self, root: Node) -> Iterator[dict[str, list[Node]]]:
        for _, captures in QueryCursor(self.query).matches(root):
            yield captures


class LanguageAdapter(ABC):
    name: str
    extensions: frozenset[str]
    # Node types that mention a name, outside strings and comments.
    identifier_types: frozenset[str]

    def handles(self, path: str) -> bool:
        return PurePosixPath(path).suffix in self.extensions

    @abstractmethod
    def grammar(self, path: str) -> Grammar: ...

    @abstractmethod
    def index(self, path: str, source: bytes) -> FileIndex: ...

    @abstractmethod
    def resolve_import(self, importer: str, module: str, files: RepoFiles) -> str | None:
        """The repository file that `module` refers to when imported from `importer`."""

    def resolve_submodule(
        self, importer: str, module: str, name: str, files: RepoFiles
    ) -> str | None:
        """The file behind an imported name that is itself a module. Only some languages do this."""
        return None

    def mentions(self, path: str, source: bytes, names: set[str]) -> list[tuple[str, int]]:
        """Where any of `names` is used as an identifier: (name, line) pairs in file order."""
        wanted = {name.encode() for name in names}
        found: list[tuple[str, int]] = []
        stack = [self.grammar(path).parse(source)]
        while stack:
            node = stack.pop()
            if node.type in self.identifier_types:
                if node.text in wanted:
                    found.append((text_of(node), line_of(node)))
            else:
                stack.extend(reversed(node.children))
        return found


def text_of(node: Node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


def line_of(node: Node) -> int:
    return node.start_point.row + 1


def end_line_of(node: Node) -> int:
    return node.end_point.row + 1


def signature_of(node: Node, body: Node | None, limit: int = 1_000) -> str:
    """The source from the start of a definition to its body, on one line."""
    end = body.start_byte if body is not None else node.end_byte
    raw = (node.text or b"")[: end - node.start_byte]
    text = " ".join(raw.decode("utf-8", errors="replace").split()).rstrip("{ ").rstrip()
    return text if len(text) <= limit else f"{text[:limit]}..."


def ancestors(node: Node) -> Iterator[Node]:
    parent = node.parent
    while parent is not None:
        yield parent
        parent = parent.parent
