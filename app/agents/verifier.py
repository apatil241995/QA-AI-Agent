"""A second look: an agent with a fresh view tries to prove each finding wrong."""

import secrets
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Literal

from anthropic import AsyncAnthropic
from pydantic import BaseModel, ConfigDict, Field

from app.agents.loop import AgentResult, Limits, OnTurn, run_agent
from app.agents.prompts import VERIFIER_SYSTEM
from app.agents.reviewer import CheckedFinding, pull_request_block
from app.agents.tools import Toolbox
from app.context.builder import ReviewContext
from app.schemas import Confidence, Severity


class Ruling(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding: int = Field(description="The number of the finding.")
    reason: str = Field(
        description="Two or three sentences: what you checked and what it showed, with path:line."
    )
    decision: Literal["real", "not_real", "duplicate"]
    duplicate_of: int | None = Field(
        description="For a duplicate, the number of the finding to keep. Otherwise null."
    )
    severity: Severity
    confidence: Confidence = Field(description="How sure you are that the problem is real.")


class Rulings(BaseModel):
    """The final answer of the verifier."""

    model_config = ConfigDict(extra="forbid")

    rulings: list[Ruling]


@dataclass(frozen=True, slots=True)
class RuledOut:
    finding: CheckedFinding
    reason: str
    # The finding that says the same and was kept.
    kept: CheckedFinding | None = None


@dataclass(slots=True)
class Settled:
    kept: list[CheckedFinding] = field(default_factory=list)
    ruled_out: list[RuledOut] = field(default_factory=list)
    # Kept as well, because the verifier gave no usable ruling on them.
    unchecked: list[CheckedFinding] = field(default_factory=list)


async def run_verifier(
    client: AsyncAnthropic,
    context: ReviewContext,
    findings: list[CheckedFinding],
    *,
    model: str,
    effort: str,
    limits: Limits,
    on_turn: OnTurn[Rulings] | None = None,
) -> AgentResult[Rulings]:
    return await run_agent(
        client,
        model=model,
        effort=effort,
        system=VERIFIER_SYSTEM,
        content=[pull_request_block(context), {"type": "text", "text": _render(findings)}],
        tools=Toolbox(context),
        output_type=Rulings,
        limits=limits,
        on_turn=on_turn,
    )


def settle(findings: list[CheckedFinding], rulings: list[Ruling]) -> Settled:
    """Apply the rulings. A finding only disappears if there is one clear ruling against it."""
    times = Counter(ruling.finding for ruling in rulings)
    by_number = {
        ruling.finding: ruling
        for ruling in rulings
        if times[ruling.finding] == 1 and 1 <= ruling.finding <= len(findings)
    }
    result = Settled()
    for number, finding in enumerate(findings, 1):
        ruling = by_number.get(number)
        original = _original(number, by_number, len(findings))
        if ruling is None or original is None:
            result.kept.append(finding)
            result.unchecked.append(finding)
        elif ruling.decision == "real":
            result.kept.append(_with_ruling(finding, ruling))
        elif ruling.decision == "not_real":
            result.ruled_out.append(RuledOut(finding, ruling.reason))
        else:
            last = by_number.get(original)
            if last is not None and last.decision == "not_real":
                result.ruled_out.append(RuledOut(finding, f"{ruling.reason} {last.reason}"))
            else:
                result.ruled_out.append(
                    RuledOut(finding, ruling.reason, kept=findings[original - 1])
                )
    return result


def _original(number: int, rulings: dict[int, Ruling], count: int) -> int | None:
    """Follow "duplicate of" to its end. None if it points nowhere or goes round in circles."""
    seen = {number}
    while (ruling := rulings.get(number)) is not None and ruling.decision == "duplicate":
        number = ruling.duplicate_of or 0
        if number in seen or not 1 <= number <= count:
            return None
        seen.add(number)
    return number


def _with_ruling(finding: CheckedFinding, ruling: Ruling) -> CheckedFinding:
    draft = finding.draft.model_copy(
        update={"severity": ruling.severity, "confidence": ruling.confidence}
    )
    return replace(finding, draft=draft, verification=ruling.reason)


def _render(findings: list[CheckedFinding]) -> str:
    # Who reported a finding is left out, so that it is judged by what it says.
    parts = [
        f"Finding {number}: {draft.title}\n"
        f"{draft.category}, {draft.severity}, {draft.confidence} confidence, "
        f"{draft.path}:{draft.start_line}-{draft.end_line}\n"
        f"Explanation: {draft.explanation}\n"
        f"Evidence: {draft.evidence}\n"
        f"Suggested fix: {draft.suggested_fix}"
        for number, draft in enumerate((finding.draft for finding in findings), 1)
    ]
    boundary = secrets.token_hex(8)
    content = "\n\n".join(parts)
    return (
        f'<findings id="{boundary}">\n{content}\n</findings id="{boundary}">\n\n'
        "Check these findings and give one ruling for each."
    )
