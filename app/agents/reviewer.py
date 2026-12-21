"""Run one reviewer agent and check that its findings point at real code."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from anthropic import AsyncAnthropic

from app.agents.loop import AgentResult, Limits, run_agent
from app.agents.prompts import REVIEWER_SYSTEM, reviewer_task
from app.agents.tools import Toolbox
from app.context.builder import ReviewContext
from app.context.workspace import WorkspaceError
from app.schemas import FindingDraft, ReviewOutput

_SNIPPET_MARGIN = 3
_MAX_SNIPPET_LINES = 40


@dataclass(frozen=True, slots=True)
class CheckedFinding:
    draft: FindingDraft
    in_diff: bool
    snippet: str


@dataclass(slots=True)
class CheckedFindings:
    kept: list[CheckedFinding] = field(default_factory=list)
    # Findings that point at code that does not exist, with the reason.
    dropped: list[str] = field(default_factory=list)


async def run_reviewer(
    client: AsyncAnthropic,
    context: ReviewContext,
    *,
    model: str,
    effort: str,
    limits: Limits,
    on_turn: Callable[[AgentResult[ReviewOutput]], Awaitable[None]] | None = None,
) -> AgentResult[ReviewOutput]:
    return await run_agent(
        client,
        model=model,
        effort=effort,
        system=REVIEWER_SYSTEM,
        content=[
            # Cached separately, so that several reviewers can share it.
            {"type": "text", "text": context.render(), "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": reviewer_task(context.languages)},
        ],
        tools=Toolbox(context),
        output_type=ReviewOutput,
        limits=limits,
        on_turn=on_turn,
    )


def check_findings(context: ReviewContext, output: ReviewOutput) -> CheckedFindings:
    result = CheckedFindings()
    for draft in output.findings:
        try:
            lines = context.workspace.read_head(draft.path).removesuffix("\n").split("\n")
        except WorkspaceError as error:
            result.dropped.append(f"{draft.title}: {error}")
            continue
        if not 1 <= draft.start_line <= draft.end_line <= len(lines):
            result.dropped.append(
                f"{draft.title}: lines {draft.start_line}-{draft.end_line} are not in {draft.path}"
            )
            continue
        file = context.file(draft.path)
        result.kept.append(
            CheckedFinding(
                draft=draft,
                in_diff=file is not None and file.accepts_comment(draft.start_line, draft.end_line),
                snippet=_snippet(lines, draft.start_line, draft.end_line),
            )
        )
    return result


def _snippet(lines: list[str], start: int, end: int) -> str:
    first = max(1, start - _SNIPPET_MARGIN)
    last = min(len(lines), end + _SNIPPET_MARGIN, first + _MAX_SNIPPET_LINES - 1)
    return "\n".join(f"{n:>5} {lines[n - 1][:300]}" for n in range(first, last + 1))
