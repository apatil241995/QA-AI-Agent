"""The read-only tools an agent can use to look around the repository."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.context.builder import ReviewContext
from app.context.workspace import WorkspaceError

_MAX_LINES = 600
_MAX_LINE_CHARS = 500
_MAX_MATCHES = 100
_MAX_REFERENCES = 100
_MAX_DEFINITIONS = 20


class ReadFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File path relative to the repository root.")
    start_line: int = Field(1, description="First line to return.")
    end_line: int | None = Field(
        None, description=f"Last line to return. At most {_MAX_LINES} lines come back per call."
    )


class SearchCode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(description="Perl-compatible regular expression, matched per line.")
    glob: str | None = Field(
        None, description="Limit the search to matching paths, for example src/**/*.ts"
    )


class FindDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(description="Name of a function, class, method or type, or Class.method.")


class FindReferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(description="Name of a function, class, method or type, or Class.method.")
    defined_in: str | None = Field(
        None, description="Path of the file that defines it, when the name is defined in several."
    )


@dataclass(frozen=True, slots=True)
class _Tool:
    description: str
    input_model: type[BaseModel]
    run: Callable[[Any], Awaitable[str]]


class Toolbox:
    def __init__(self, context: ReviewContext) -> None:
        self._context = context
        self._tools = {
            "read_file": _Tool(
                "Read a file as it is after the PR, with line numbers.", ReadFile, self._read_file
            ),
            "read_base_file": _Tool(
                "Read a file as it was before the PR, with line numbers. Use it to compare "
                "behaviour or to see deleted code. For a renamed file, use the old path.",
                ReadFile,
                self._read_base_file,
            ),
            "search_code": _Tool(
                "Search all files in the repository after the PR. Returns path:line:text.",
                SearchCode,
                self._search_code,
            ),
            "find_definition": _Tool(
                "Find where a name is defined in Python, JavaScript and TypeScript code.",
                FindDefinition,
                self._find_definition,
            ),
            "find_references": _Tool(
                "Find where a name is used in Python, JavaScript and TypeScript code. Follows "
                "imports and re-exports and says how each usage was matched. Better than "
                "search_code for finding callers.",
                FindReferences,
                self._find_references,
            ),
        }

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": tool.description,
                "input_schema": transform_schema(tool.input_model),
                "strict": True,
            }
            for name, tool in self._tools.items()
        ]

    async def run(self, name: str, arguments: object) -> tuple[str, bool]:
        """Returns the result text and whether it is an error."""
        tool = self._tools.get(name)
        if tool is None:
            return f"There is no tool named '{name}'.", True
        try:
            return await tool.run(tool.input_model.model_validate(arguments)), False
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, item['loc'])) or 'input'}: {item['msg']}"
                for item in error.errors()
            )
            return f"Invalid arguments. {problems}", True
        except WorkspaceError as error:
            return str(error), True

    async def _read_file(self, args: ReadFile) -> str:
        return _numbered(self._context.workspace.read_head(args.path), args)

    async def _read_base_file(self, args: ReadFile) -> str:
        return _numbered(await self._context.workspace.read_base(args.path), args)

    async def _search_code(self, args: SearchCode) -> str:
        matches = await self._context.workspace.search(args.pattern, args.glob)
        if not matches:
            return "No matches."
        lines = [match[:_MAX_LINE_CHARS] for match in matches[:_MAX_MATCHES]]
        if len(matches) > _MAX_MATCHES:
            lines.append(f"({len(matches) - _MAX_MATCHES} more matches. Narrow the search.)")
        return "\n".join(lines)

    async def _find_definition(self, args: FindDefinition) -> str:
        found = self._context.index.find_definitions(args.symbol)
        if not found:
            return f"No definition of '{args.symbol}' in the indexed code."
        lines = [
            f"{s.path}:{s.start_line}-{s.end_line} {s.kind} {s.qualified_name}: {s.signature}"
            for s in found[:_MAX_DEFINITIONS]
        ]
        if len(found) > _MAX_DEFINITIONS:
            lines.append(f"({len(found) - _MAX_DEFINITIONS} more definitions)")
        return "\n".join(lines)

    async def _find_references(self, args: FindReferences) -> str:
        index = self._context.index
        found = index.find_definitions(args.symbol)
        if args.defined_in:
            found = [symbol for symbol in found if symbol.path == args.defined_in]
        if not found:
            return f"No definition of '{args.symbol}' in the indexed code. Try search_code."
        if len({symbol.path for symbol in found}) > 1:
            places = "\n".join(f"- {symbol.path}:{symbol.start_line}" for symbol in found)
            return f"'{args.symbol}' has several definitions. Set defined_in to one of:\n{places}"
        references = await asyncio.to_thread(index.find_references, found[0])
        if not references:
            return "No usages found."
        lines = [
            f"{r.path}:{r.line}: {r.text} [{r.match.label}]" for r in references[:_MAX_REFERENCES]
        ]
        if len(references) > _MAX_REFERENCES:
            lines.append(f"({len(references) - _MAX_REFERENCES} more usages)")
        return "\n".join(lines)


def _numbered(text: str, args: ReadFile) -> str:
    lines = text.removesuffix("\n").split("\n")
    start = max(1, args.start_line)
    if start > len(lines):
        return f"The file has only {len(lines)} lines."
    end = min(len(lines), args.end_line or len(lines), start + _MAX_LINES - 1)
    if end < start:
        return "end_line is before start_line."
    out = []
    for number in range(start, end + 1):
        line = lines[number - 1]
        if len(line) > _MAX_LINE_CHARS:
            line = f"{line[:_MAX_LINE_CHARS]} [line cut]"
        out.append(f"{number:>6} {line}")
    if end < len(lines) and (args.end_line is None or args.end_line > end):
        out.append(f"(file continues to line {len(lines)}; read on from line {end + 1})")
    return "\n".join(out)
