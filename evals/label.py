"""Let a person judge new findings in the dashboard, and keep what they decide in the cases."""

from sqlalchemy import update

from app.models import Finding, Review
from app.schemas import FindingStatus
from evals.cases import Case, Known, Location
from evals.runner import Run
from evals.score import ReviewScore, Verdict


async def show_known_verdicts(run: Run, scores: list[ReviewScore]) -> int:
    """Mark findings that are already known, so that the dashboard asks only about new ones."""
    undecided = 0
    async with run.sessions.begin() as session:
        for score in scores:
            decided = {f.id for f in score.review.findings if f.decisions}
            for finding_id, verdict in score.verdicts.items():
                if finding_id in decided:
                    continue
                if verdict is Verdict.UNJUDGED:
                    undecided += 1
                    status = FindingStatus.PENDING
                else:
                    status = FindingStatus.APPROVED if verdict.useful else FindingStatus.REJECTED
                await session.execute(
                    update(Finding).where(Finding.id == finding_id).values(status=status)
                )
    return undecided


def learn(case: Case, review: Review, source: str) -> int:
    """Add a person's decisions about a review to its case. Returns how many were new."""
    added = 0
    for finding in review.findings:
        if not finding.decisions:
            continue
        decision = finding.decisions[-1]
        if finding.status in {FindingStatus.APPROVED, FindingStatus.PUBLISHED}:
            target = case.real
        # A duplicate is about a real problem, so it must not become a known false alarm.
        elif finding.status == FindingStatus.REJECTED and decision.reject_reason != "duplicate":
            target = case.false_alarms
        else:
            continue
        origin = f"{source}, finding {finding.id}"
        if any(item.source.startswith(origin) for item in [*case.real, *case.false_alarms]):
            continue
        why = ", ".join(filter(None, [decision.reject_reason, decision.note]))
        target.append(
            Known(
                summary=f"{finding.title}: {finding.explanation}",
                locations=[
                    Location(
                        path=finding.path,
                        start_line=finding.start_line,
                        end_line=finding.end_line,
                    )
                ],
                source=f"{origin}: {why}" if why else origin,
            )
        )
        added += 1
    return added
