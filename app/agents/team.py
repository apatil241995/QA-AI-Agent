"""Turn a pull request into findings, with one agent or with a team of them.

A team is several reviewers that work at the same time, each with their own focus, and a verifier
that tries to prove their findings wrong.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from anthropic import AsyncAnthropic

from app.agents.loop import AgentResult, Limits, Purse
from app.agents.prompts import TEAM
from app.agents.recorder import RunRecorder
from app.agents.reviewer import CheckedFinding, check_findings, run_reviewer
from app.agents.verifier import RuledOut, run_verifier, settle
from app.config import Settings
from app.context.builder import ReviewContext
from app.schemas import ReviewOutput, RunStatus

# The rest is for the verifier, which also gets what the reviewers leave over.
_REVIEWERS_SHARE = 0.75

ROLE_LABELS = {
    "reviewer": "reviewer",
    "correctness": "correctness reviewer",
    "security": "security reviewer",
    "performance": "performance reviewer",
    "cross_file": "cross-file reviewer",
    "verifier": "checker",
}


@dataclass(slots=True)
class Outcome:
    """What the agents concluded."""

    summary: str | None = None
    findings: list[CheckedFinding] = field(default_factory=list)
    # Why there is no result at all.
    error: str | None = None
    # What did not happen, although there is a result.
    incomplete: list[str] = field(default_factory=list)
    # Findings that point at code that does not exist.
    dropped: list[str] = field(default_factory=list)
    ruled_out: list[RuledOut] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Job:
    claude: AsyncAnthropic
    context: ReviewContext
    settings: Settings
    recorder: RunRecorder
    budget_usd: float
    on_stage: Callable[[str], Awaitable[None]]

    def limits(self, purse: Purse) -> Limits:
        return Limits(
            max_turns=self.settings.max_turns,
            max_output_tokens=self.settings.max_output_tokens,
            purse=purse,
        )


async def review_alone(job: Job) -> Outcome:
    await job.on_stage("Reviewing")
    limits = job.limits(Purse(job.budget_usd))
    run_id, result = await _run_reviewer(job, None, limits)
    if result.output is None:
        return Outcome(error=result.error)
    checked = check_findings(job.context, result.output, run_id)
    return Outcome(
        summary=result.output.summary,
        findings=checked.kept,
        incomplete=[result.error] if result.status is RunStatus.LIMITED and result.error else [],
        dropped=checked.dropped,
    )


async def review_as_team(job: Job) -> Outcome:
    purse = Purse(job.budget_usd * _REVIEWERS_SHARE)
    results = await _run_reviewers(job, purse)

    outcome = Outcome()
    for role, (run_id, result) in results.items():
        if result.output is None:
            outcome.incomplete.append(f"The {ROLE_LABELS[role]} failed: {result.error}")
            continue
        if result.status is RunStatus.LIMITED:
            outcome.incomplete.append(f"The {ROLE_LABELS[role]} stopped early: {result.error}")
        checked = check_findings(job.context, result.output, run_id)
        outcome.summary = outcome.summary or result.output.summary
        outcome.findings += checked.kept
        outcome.dropped += checked.dropped
    if all(result.output is None for _, result in results.values()):
        errors = dict.fromkeys(result.error for _, result in results.values())
        return Outcome(error=" ".join(error for error in errors if error))
    if outcome.findings:
        await _verify(job, outcome, job.budget_usd - purse.spent_usd)
    return outcome


async def _run_reviewers(
    job: Job, purse: Purse
) -> dict[str, tuple[int, AgentResult[ReviewOutput]]]:
    limits = job.limits(purse)
    # The reviewers share everything up to their own task, so the first one fills the prompt cache
    # for the rest. It can be read as soon as the first answer starts to arrive.
    cache_ready = asyncio.Event()
    finished = 0

    async def review(role: str, *, first: bool) -> tuple[int, AgentResult[ReviewOutput]]:
        nonlocal finished
        if not first:
            await cache_ready.wait()
        try:
            result = await _run_reviewer(job, role, limits, on_output=cache_ready.set)
        finally:
            cache_ready.set()
        finished += 1
        await job.on_stage(f"Reviewing, {finished} of {len(TEAM)} reviewers done")
        return result

    await job.on_stage(f"Reviewing with {len(TEAM)} reviewers")
    async with asyncio.TaskGroup() as group:
        tasks = {
            role: group.create_task(review(role, first=position == 0))
            for position, role in enumerate(TEAM)
        }
    return {role: task.result() for role, task in tasks.items()}


async def _run_reviewer(
    job: Job, role: str | None, limits: Limits, on_output: Callable[[], None] | None = None
) -> tuple[int, AgentResult[ReviewOutput]]:
    return await job.recorder.record(
        role or "reviewer",
        lambda on_turn: run_reviewer(
            job.claude,
            job.context,
            role=role,
            model=job.settings.model,
            effort=job.settings.reviewer_effort,
            limits=limits,
            on_turn=on_turn,
            on_output=on_output,
        ),
    )


async def _verify(job: Job, outcome: Outcome, budget_usd: float) -> None:
    """Without a usable ruling a finding stays, and the review says it was not double-checked."""
    if budget_usd <= 0:
        outcome.incomplete.append(
            "The findings were not double-checked: the cost limit was reached."
        )
        return
    await job.on_stage(f"Double-checking {len(outcome.findings)} findings")
    _, result = await job.recorder.record(
        "verifier",
        lambda on_turn: run_verifier(
            job.claude,
            job.context,
            outcome.findings,
            model=job.settings.model,
            effort=job.settings.verifier_effort,
            limits=job.limits(Purse(budget_usd)),
            on_turn=on_turn,
        ),
    )
    if result.output is None:
        outcome.incomplete.append(f"The findings were not double-checked: {result.error}")
        return
    if result.status is RunStatus.LIMITED:
        outcome.incomplete.append(f"The checker stopped early: {result.error}")
    settled = settle(outcome.findings, result.output.rulings)
    outcome.findings = settled.kept
    outcome.ruled_out = settled.ruled_out
    outcome.incomplete += [
        f"This finding was not double-checked: {finding.draft.title}"
        for finding in settled.unchecked
    ]
