"""An index of the repository: where things are defined and where they are used.

References are matched by name and import, not by types. Each one says how it was matched so the
agent knows which to trust and which to check.
"""

from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum

from app.context.filters import skip_reason
from app.context.languages import adapter_for
from app.context.languages.base import FileIndex, RepoFiles, Symbol
from app.context.workspace import Workspace, WorkspaceError


class Match(IntEnum):
    """How a reference was tied to a definition, strongest first."""

    IMPORTED = 0
    SAME_FILE = 1
    VIA_MODULE = 2
    NAME_ONLY = 3

    @property
    def label(self) -> str:
        return {
            Match.IMPORTED: "imported from the definition",
            Match.SAME_FILE: "same file as the definition",
            Match.VIA_MODULE: "file imports the defining module or class",
            Match.NAME_ONLY: "same name only, may be unrelated",
        }[self]


@dataclass(frozen=True, slots=True)
class Reference:
    path: str
    line: int
    text: str
    match: Match


class RepositoryIndex:
    def __init__(self, files: RepoFiles, *, unindexed: int = 0) -> None:
        self._files = files
        self._sources: dict[str, bytes] = {}
        self._indexes: dict[str, FileIndex] = {}
        self._definitions: dict[str, list[Symbol]] = defaultdict(list)
        # Filled on first use, once every file has been added.
        self._resolved: dict[tuple[str, str], str | None] = {}
        self._reexport_cache: dict[str, list[tuple[str, str, str]]] | None = None
        # Source files beyond the size limit, which lookups will miss.
        self.unindexed = unindexed

    @classmethod
    def build(
        cls, workspace: Workspace, paths: list[str], *, removed_paths: set[str], max_files: int
    ) -> "RepositoryIndex":
        """`removed_paths` stay resolvable, so imports of a deleted file are still recognised."""

        def read(path: str) -> str | None:
            try:
                return workspace.read_head(path)
            except WorkspaceError:
                return None

        candidates = [path for path in paths if adapter_for(path) and skip_reason(path) is None]
        index = cls(
            RepoFiles(frozenset(paths) | removed_paths, read),
            unindexed=max(0, len(candidates) - max_files),
        )
        for path in candidates[:max_files]:
            text = read(path)
            if text is not None:
                index.add(path, text)
        return index

    def add(self, path: str, text: str) -> None:
        adapter = adapter_for(path)
        if adapter is None:
            raise ValueError(f"No language adapter for {path}")
        source = text.encode()
        self._sources[path] = source
        self._indexes[path] = file_index = adapter.index(path, source)
        for symbol in file_index.symbols:
            self._definitions[symbol.name].append(symbol)

    def file(self, path: str) -> FileIndex | None:
        return self._indexes.get(path)

    def find_definitions(self, name: str) -> list[Symbol]:
        """Accepts `name` or `Class.name`."""
        owner, _, short = name.rpartition(".")
        found = self._definitions.get(short, [])
        return [symbol for symbol in found if not owner or symbol.parent == owner.split(".")[-1]]

    def find_references(self, symbol: Symbol) -> list[Reference]:
        is_default = False
        defining = self._indexes.get(symbol.path)
        if defining is not None and defining.default_export == symbol.name:
            is_default = True
        # Importers name the class, not the method, so follow the class through imports.
        exported = symbol.parent or symbol.name
        owner_is_default = defining is not None and defining.default_export == exported
        exports = self._exports(symbol.path, exported, is_default or owner_is_default)
        module_paths = {path for path, _ in exports}

        references: list[Reference] = []
        for path, source in self._sources.items():
            names = self._local_names(path, symbol, exports, module_paths)
            if not any(name.encode() in source for name in names):
                continue
            adapter = adapter_for(path)
            if adapter is None:
                continue
            lines = source.decode().split("\n")
            definition_lines = {
                definition.start_line
                for definition in self._indexes[path].symbols
                if definition.name == symbol.name
            }
            # One entry per line, with the strongest match on it.
            best: dict[int, Match] = {}
            for name, line in adapter.mentions(path, source, set(names)):
                is_definition = name == symbol.name and _defines(
                    lines[line - 1], line, definition_lines, symbol, path
                )
                if not is_definition:
                    best[line] = min(names[name], best.get(line, Match.NAME_ONLY))
            references.extend(
                Reference(path, line, lines[line - 1].strip()[:200], match)
                for line, match in best.items()
            )
        references.sort(key=lambda ref: (ref.match, ref.path, ref.line))
        return references

    def _exports(self, path: str, name: str, is_default: bool) -> set[tuple[str, str]]:
        """Every (file, exported name) that leads to the symbol, following re-exports."""
        found = {(path, name)} | ({(path, "default")} if is_default else set())
        pending = list(found)
        importers = self._reexporters()
        while pending:
            source_path, source_name = pending.pop()
            for importer, imported, local in importers.get(source_path, ()):
                if imported == source_name:
                    exported = (importer, local)
                elif imported == "*" and source_name != "default":
                    exported = (importer, source_name)
                else:
                    continue
                if exported not in found:
                    found.add(exported)
                    pending.append(exported)
        return found

    def _resolve(self, importer: str, module: str) -> str | None:
        key = (importer, module)
        if key not in self._resolved:
            adapter = adapter_for(importer)
            self._resolved[key] = (
                adapter.resolve_import(importer, module, self._files) if adapter else None
            )
        return self._resolved[key]

    def _reexporters(self) -> dict[str, list[tuple[str, str, str]]]:
        if self._reexport_cache is None:
            table: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
            for path, file_index in self._indexes.items():
                for item in file_index.imports:
                    if not item.reexport:
                        continue
                    target = self._resolve(path, item.module)
                    if target is None:
                        continue
                    table[target].extend((path, n.imported, n.local) for n in item.names)
                    if item.star:
                        table[target].append((path, "*", "*"))
            self._reexport_cache = dict(table)
        return self._reexport_cache

    def _local_names(
        self,
        path: str,
        symbol: Symbol,
        exports: set[tuple[str, str]],
        module_paths: set[str],
    ) -> dict[str, Match]:
        """The names that can refer to the symbol inside one file, and how sure each one is."""
        names = {symbol.name: Match.NAME_ONLY}

        def note(name: str, match: Match) -> None:
            names[name] = min(match, names.get(name, Match.NAME_ONLY))

        if path == symbol.path:
            note(symbol.name, Match.SAME_FILE)
        adapter = adapter_for(path)
        if adapter is None:
            return names
        for item in self._indexes[path].imports:
            target = self._resolve(path, item.module)
            for name in item.names:
                if target is not None and (target, name.imported) in exports:
                    if symbol.parent:
                        note(symbol.name, Match.VIA_MODULE)
                    else:
                        note(name.local, Match.IMPORTED)
                submodule = adapter.resolve_submodule(path, item.module, name.imported, self._files)
                if submodule in module_paths:
                    note(symbol.name, Match.VIA_MODULE)
            if target is None:
                continue
            if item.star and (target, symbol.name) in exports:
                note(symbol.name, Match.IMPORTED)
            if item.namespace and target in module_paths:
                note(symbol.name, Match.VIA_MODULE)
                if (target, "default") in exports and not symbol.parent:
                    note(item.namespace, Match.IMPORTED)  # const x = require("./x")
        return names


def _defines(text: str, line: int, definition_lines: set[int], symbol: Symbol, path: str) -> bool:
    """Whether this mention is a definition of the name and not a use of it."""
    if line in definition_lines:
        return True
    # A decorated Python function starts at its decorator, above the line with its name.
    stripped = text.lstrip()
    return path.endswith((".py", ".pyi")) and stripped.startswith(
        (f"def {symbol.name}", f"async def {symbol.name}", f"class {symbol.name}")
    )
