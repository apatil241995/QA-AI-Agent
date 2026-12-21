"""Run linters over the changed files and keep what they say about changed lines.

The results are hints for the reviewer, not findings. Linters run on a separate copy that holds
only the changed source files, so config and ignore files from the PR cannot affect them.
"""

import asyncio
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT
from app.context.process import CommandTimeout, run
from app.context.workspace import Workspace, WorkspaceError

logger = logging.getLogger(__name__)

_RULES = Path(__file__).parent / "rules"
_OXLINT = PROJECT_ROOT / "node_modules" / ".bin" / "oxlint"
_VENV_BIN = Path(sys.executable).parent


@dataclass(frozen=True, slots=True)
class Hint:
    tool: str
    rule: str
    path: str
    line: int
    message: str


@dataclass(frozen=True, slots=True)
class _Linter:
    name: str
    suffixes: tuple[str, ...]
    command: tuple[str, ...]
    parse: Callable[[Any], list[tuple[str, int, str, str]]]  # path, line, rule, message
    # Linters exit with 1 when they find something.
    ok_codes: tuple[int, ...] = (0, 1)


def _parse_ruff(data: Any) -> list[tuple[str, int, str, str]]:
    return [
        (item["filename"], item["location"]["row"], item["code"] or "syntax", item["message"])
        for item in data
    ]


def _parse_bandit(data: Any) -> list[tuple[str, int, str, str]]:
    return [
        (item["filename"], item["line_number"], item["test_id"], item["issue_text"])
        for item in data["results"]
    ]


def _parse_oxlint(data: Any) -> list[tuple[str, int, str, str]]:
    return [
        (
            item["filename"],
            item["labels"][0]["span"]["line"] if item.get("labels") else 1,
            item.get("code") or "syntax",
            item["message"],
        )
        for item in data["diagnostics"]
    ]


def _parse_semgrep(data: Any) -> list[tuple[str, int, str, str]]:
    return [
        (
            item["path"],
            item["start"]["line"],
            item["check_id"].rpartition(".")[2],
            item["extra"]["message"],
        )
        for item in data["results"]
    ]


_PYTHON = (".py", ".pyi")
_JAVASCRIPT = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts")
_LINTERS = (
    _Linter(
        "ruff",
        _PYTHON,
        (
            str(_VENV_BIN / "ruff"), "check", "--isolated", "--no-cache", "--ignore-noqa",
            "--output-format=json", "--select=E9,F,B,ASYNC,PERF,PLE,PLW,RET", "--",
        ),
        _parse_ruff,
    ),
    _Linter(
        "bandit",
        _PYTHON,
        (
            str(_VENV_BIN / "bandit"), "--quiet", "--format=json", "--exit-zero", "--ignore-nosec",
            "--skip=B101",  # "assert used", which is every line of a test file
        ),
        _parse_bandit,
    ),
    _Linter(
        "oxlint",
        _JAVASCRIPT,
        (
            str(_OXLINT), f"--config={_RULES / 'oxlint.json'}", "--disable-nested-config",
            "--no-ignore", "--format=json",
        ),
        _parse_oxlint,
    ),
    _Linter(
        "semgrep",
        _JAVASCRIPT,
        (
            str(_VENV_BIN / "semgrep"), "scan", f"--config={_RULES / 'semgrep'}", "--json",
            "--quiet", "--metrics=off", "--disable-version-check", "--disable-nosem",
            "--no-git-ignore",
        ),
        _parse_semgrep,
    ),
)  # fmt: skip


async def collect_hints(
    workspace: Workspace, changed_lines: dict[str, set[int]], *, seconds: float
) -> tuple[list[Hint], dict[str, str]]:
    """Returns the hints, and the linters that failed with the reason for each."""
    folder = workspace.root / "lint"
    copied = await asyncio.to_thread(_copy_sources, workspace, list(changed_lines), folder)

    async def run_linter(linter: _Linter) -> tuple[list[Hint], str | None]:
        targets = [f"./{path}" for path in copied if path.endswith(linter.suffixes)]
        if not targets:
            return [], None
        try:
            code, stdout, stderr = await run(
                [*linter.command, *targets],
                cwd=folder,
                env={
                    "HOME": str(workspace.root),
                    "SEMGREP_SEND_METRICS": "off",
                    "SEMGREP_ENABLE_VERSION_CHECK": "0",
                },
                seconds=seconds,
            )
            if code not in linter.ok_codes:
                detail = stderr.decode("utf-8", errors="replace").strip()[-300:]
                return [], f"exit code {code}: {detail}"
            rows = linter.parse(json.loads(stdout))
        except CommandTimeout as error:
            return [], str(error)
        except FileNotFoundError:
            return [], "not installed"
        except (ValueError, KeyError, TypeError, IndexError) as error:
            logger.warning("Could not read %s output", linter.name, exc_info=error)
            return [], "its output could not be read"
        hints = []
        for raw_path, line, rule, message in rows:
            path = _relative(raw_path, folder)
            if line in changed_lines.get(path, ()):
                hints.append(Hint(linter.name, rule, path, line, " ".join(message.split())[:300]))
        return hints, None

    results = await asyncio.gather(*(run_linter(linter) for linter in _LINTERS))
    hints = sorted(
        (hint for found, _ in results for hint in found),
        key=lambda hint: (hint.path, hint.line, hint.tool, hint.rule),
    )
    failures = {
        linter.name: reason
        for linter, (_, reason) in zip(_LINTERS, results, strict=True)
        if reason is not None
    }
    return hints, failures


def _copy_sources(workspace: Workspace, paths: list[str], folder: Path) -> list[str]:
    folder.mkdir()
    # Semgrep skips tests by default. An empty ignore file turns that off.
    (folder / ".semgrepignore").write_text("")
    copied = []
    for path in paths:
        if not path.endswith(_PYTHON + _JAVASCRIPT):
            continue
        try:
            source = workspace.resolve(path)
            text = workspace.read_head(path)
        except WorkspaceError:
            continue
        target = folder / source.relative_to(workspace.head_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        copied.append(path)
    return copied


def _relative(path: str, folder: Path) -> str:
    full = (folder / path).resolve()
    return full.relative_to(folder).as_posix() if full.is_relative_to(folder) else path
