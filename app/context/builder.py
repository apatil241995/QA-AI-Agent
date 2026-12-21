"""Gather everything a reviewer needs to know about a pull request before any model call."""

import asyncio
import secrets
from dataclasses import dataclass, field

from app.config import Settings
from app.context.filters import skip_reason
from app.context.indexer import Reference, RepositoryIndex
from app.context.languages import adapter_for
from app.context.languages.base import FileIndex, Symbol
from app.context.static_analysis import Hint, collect_hints
from app.context.workspace import Workspace, WorkspaceError
from app.github.client import PullRequest
from app.github.diff import FileDiff, FileStatus

_MAX_BODY_CHARS = 8_000
_MAX_REFERENCES_SHOWN = 15
_MAX_HINTS_SHOWN = 100
_MAX_SYMBOLS_SHOWN = 150


@dataclass(frozen=True, slots=True)
class SkippedFile:
    path: str
    reason: str
    # True when the file deserved a review and did not get one.
    incomplete: bool = False


@dataclass(frozen=True, slots=True)
class ChangedSymbol:
    symbol: Symbol
    change: str
    references: list[Reference]


@dataclass(frozen=True, slots=True)
class SettledFinding:
    """A finding from an earlier review of the same PR that a person has dealt with."""

    title: str
    path: str
    line: int
    posted: bool
    reject_reason: str | None
    note: str | None


@dataclass
class ReviewContext:
    pull: PullRequest
    workspace: Workspace
    index: RepositoryIndex
    files: list[FileDiff]
    skipped: list[SkippedFile]
    languages: list[str]
    symbols: list[ChangedSymbol]
    hints: list[Hint]
    linter_failures: dict[str, str]
    settled: list[SettledFinding] = field(default_factory=list)
    # Marks where untrusted text starts and ends. Random, so a PR cannot forge the closing tag.
    boundary: str = field(default_factory=lambda: secrets.token_hex(8))

    def file(self, path: str) -> FileDiff | None:
        return next((file for file in self.files if file.path == path), None)

    @property
    def incomplete_reasons(self) -> list[str]:
        reasons = [f"{file.path}: {file.reason}" for file in self.skipped if file.incomplete]
        if self.index.unindexed:
            reasons.append(
                f"{self.index.unindexed} source files were not indexed, so some callers may be "
                "missing"
            )
        return reasons

    def render(self) -> str:
        pull = self.pull
        body = pull.body.strip() or "(no description)"
        if len(body) > _MAX_BODY_CHARS:
            body = f"{body[:_MAX_BODY_CHARS]}\n[description cut, {len(body)} characters]"
        sections = [
            f"Repository: {pull.ref.owner}/{pull.ref.repo}\n"
            f"PR #{pull.ref.number} into {pull.base_branch}: {pull.title}\n\n{body}",
            "## Diff\nColumns: old line, new line, change.\n\n"
            + "\n\n".join(file.render() for file in self.files),
        ]
        if self.skipped:
            listing = "\n".join(f"- {file.path} ({file.reason})" for file in self.skipped)
            sections.append(f"## Changed files not shown\n{listing}")
        if self.symbols:
            sections.append(self._render_symbols())
        if self.hints:
            shown = self.hints[:_MAX_HINTS_SHOWN]
            lines = [f"- {h.path}:{h.line} [{h.tool} {h.rule}] {h.message}" for h in shown]
            if len(self.hints) > len(shown):
                lines.append(f"- ({len(self.hints) - len(shown)} more not shown)")
            sections.append("## Linter hints on changed lines\n" + "\n".join(lines))
        content = "\n\n".join(sections)
        return (
            f'<pull_request id="{self.boundary}">\n{content}\n</pull_request id="{self.boundary}">'
        )

    def _render_symbols(self) -> str:
        lines = [
            "## Changed definitions and where they are used",
            "Usages are matched by name and import, not by type.",
        ]
        for item in self.symbols[:_MAX_SYMBOLS_SHOWN]:
            symbol = item.symbol
            lines.append(
                f"\n{symbol.kind} {symbol.qualified_name} at {symbol.path}:{symbol.start_line} "
                f"({item.change})"
            )
            if not item.references:
                lines.append("  no usages found")
            for reference in item.references[:_MAX_REFERENCES_SHOWN]:
                lines.append(
                    f"  {reference.path}:{reference.line}: {reference.text} "
                    f"[{reference.match.label}]"
                )
            hidden = len(item.references) - _MAX_REFERENCES_SHOWN
            if hidden > 0:
                lines.append(f"  ({hidden} more, use find_references)")
        hidden = len(self.symbols) - _MAX_SYMBOLS_SHOWN
        if hidden > 0:
            lines.append(f"\n({hidden} more changed definitions not shown)")
        return "\n".join(lines)


async def build_context(
    pull: PullRequest, workspace: Workspace, settings: Settings
) -> ReviewContext:
    diff = await workspace.diff()
    files, skipped = _select(diff, settings)
    gone = {
        file.old_path for file in diff if file.status in {FileStatus.DELETED, FileStatus.RENAMED}
    }
    paths = await workspace.list_files()
    index, (hints, failures) = await asyncio.gather(
        asyncio.to_thread(
            RepositoryIndex.build,
            workspace,
            # Changed files first, so the size limit can never leave them out.
            _changed_first(paths, files),
            removed_paths=gone,
            max_files=settings.max_indexed_files,
        ),
        collect_hints(
            workspace,
            {f.path: f.added_lines for f in files if f.status is not FileStatus.DELETED},
            seconds=settings.linter_timeout_seconds,
        ),
    )
    base_indexes = await _index_base_versions(files, workspace)
    symbols = await asyncio.to_thread(_changed_symbols, files, base_indexes, index)
    return ReviewContext(
        pull=pull,
        workspace=workspace,
        index=index,
        files=files,
        skipped=skipped,
        languages=sorted(
            {item.language for f in files if (item := index.file(f.path))}
            | {item.language for item in base_indexes.values()}
        ),
        symbols=symbols,
        hints=hints,
        linter_failures=failures,
    )


def _select(diff: list[FileDiff], settings: Settings) -> tuple[list[FileDiff], list[SkippedFile]]:
    files: list[FileDiff] = []
    skipped: list[SkippedFile] = []
    budget = settings.max_diff_lines
    # Smallest first, so one huge file cannot push out many ordinary ones.
    for file in sorted(diff, key=lambda f: f.line_count):
        reason = skip_reason(file.path) or ("binary file" if file.binary else None)
        if reason:
            skipped.append(SkippedFile(file.path, reason))
        elif file.line_count > settings.max_file_diff_lines:
            reason = f"diff of {file.line_count} lines is over the limit per file"
            skipped.append(SkippedFile(file.path, reason, incomplete=True))
        elif file.line_count > budget:
            reason = "the PR is over the total diff limit"
            skipped.append(SkippedFile(file.path, reason, incomplete=True))
        else:
            budget -= file.line_count
            files.append(file)
    files.sort(key=lambda f: f.path)
    skipped.sort(key=lambda f: f.path)
    return files, skipped


def _changed_first(paths: list[str], files: list[FileDiff]) -> list[str]:
    changed = {file.path for file in files}
    return sorted(paths, key=lambda path: path not in changed)


async def _index_base_versions(files: list[FileDiff], workspace: Workspace) -> dict[str, FileIndex]:
    """The base version of each changed file, keyed by its current path."""

    async def load(file: FileDiff) -> tuple[str, FileIndex] | None:
        adapter = adapter_for(file.old_path)
        if file.status is FileStatus.ADDED or adapter is None:
            return None
        try:
            text = await workspace.read_base(file.old_path)
        except WorkspaceError:
            return None
        return file.path, await asyncio.to_thread(adapter.index, file.old_path, text.encode())

    limit = asyncio.Semaphore(8)

    async def limited(file: FileDiff) -> tuple[str, FileIndex] | None:
        async with limit:
            return await load(file)

    loaded = await asyncio.gather(*(limited(file) for file in files))
    return dict(item for item in loaded if item is not None)


def _changed_symbols(
    files: list[FileDiff], base_indexes: dict[str, FileIndex], index: RepositoryIndex
) -> list[ChangedSymbol]:
    found: list[ChangedSymbol] = []
    for file in files:
        head = index.file(file.path)
        base = base_indexes.get(file.path)
        head_symbols = head.symbols if head else []
        before = {symbol.qualified_name: symbol for symbol in base.symbols} if base else {}
        names = {symbol.qualified_name for symbol in head_symbols}
        for symbol in _innermost(head_symbols, file.touched_lines, before):
            old = before.get(symbol.qualified_name)
            if old is None:
                change = "new"
            elif old.signature != symbol.signature:
                change = f"signature changed, was: {old.signature}"
            else:
                change = "body changed"
            # Usages of something new are part of the diff already.
            references = index.find_references(symbol) if old is not None else []
            found.append(ChangedSymbol(symbol, change, references))
        for name, symbol in before.items():
            if name not in names:
                moved = [s for s in index.find_definitions(name) if s.path != symbol.path]
                change = f"removed, now at {moved[0].path}" if moved else "removed"
                found.append(ChangedSymbol(symbol, change, index.find_references(symbol)))
    return found


def _innermost(symbols: list[Symbol], touched: set[int], before: dict[str, Symbol]) -> list[Symbol]:
    """The smallest definition around each touched line, plus any with a changed signature."""
    chosen: dict[int, Symbol] = {}
    for line in touched:
        around = [s for s in symbols if s.start_line <= line <= s.end_line]
        if around:
            symbol = min(around, key=lambda s: s.end_line - s.start_line)
            chosen[id(symbol)] = symbol
    for symbol in symbols:
        old = before.get(symbol.qualified_name)
        if old is not None and old.signature != symbol.signature:
            chosen[id(symbol)] = symbol
    return sorted(chosen.values(), key=lambda s: s.start_line)
