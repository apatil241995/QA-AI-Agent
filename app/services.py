"""Actions that the API and the dashboard share."""

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.automatic import drop_held, same_pull
from app.github.client import PullRequestRef
from app.models import Decision, Finding, Review
from app.schemas import FindingStatus, FindingUpdate, ReviewStatus
from app.worker import Worker


class NotFoundError(Exception):
    pass


class LockedError(Exception):
    pass


async def submit_review(session: AsyncSession, worker: Worker, pr_url: str) -> tuple[Review, bool]:
    """Queue a review, or return the one in progress for this PR. Raises ValueError for a bad URL.

    The second value says whether a new review was created.
    """
    ref = PullRequestRef.from_url(pr_url)
    await drop_held(session, ref)
    # There can be two: one that is running, and one that waits for the commits pushed since.
    active = await session.scalar(
        select(Review)
        .where(same_pull(ref), Review.status.in_([ReviewStatus.QUEUED, ReviewStatus.RUNNING]))
        .order_by(Review.id.desc())
        .limit(1)
    )
    if active is not None:
        if active.automatic and active.status == ReviewStatus.QUEUED:
            # Now a person wants it: no waiting, and the rules for automatic reviews do not apply.
            active.automatic, active.not_before, active.stage = False, None, None
        await session.commit()
        worker.wake()
        return active, False
    review = Review(owner=ref.owner, repo=ref.repo, pr_number=ref.number)
    session.add(review)
    await session.commit()
    worker.wake()
    return review, True


async def replaced_by(session: AsyncSession, reviews: list[Review]) -> dict[int, int]:
    """Which of these reviews have a newer finished one of the same PR, and the newest one's id."""
    finished = await session.execute(
        select(Review.id, Review.owner, Review.repo, Review.pr_number)
        .where(
            Review.pr_number.in_({review.pr_number for review in reviews}),
            Review.status.in_([ReviewStatus.COMPLETED, ReviewStatus.PARTIAL]),
        )
        .order_by(Review.id)
    )
    newest = {(owner.lower(), repo.lower(), number): id_ for id_, owner, repo, number in finished}
    found = {
        review.id: newest.get((review.owner.lower(), review.repo.lower(), review.pr_number), 0)
        for review in reviews
    }
    return {old: new for old, new in found.items() if new > old}


async def get_review(session: AsyncSession, review_id: int) -> Review:
    review = await session.scalar(
        select(Review)
        .where(Review.id == review_id)
        .options(
            selectinload(Review.findings).selectinload(Finding.decisions),
            selectinload(Review.agent_runs),
        )
    )
    if review is None:
        raise NotFoundError("There is no review with this id.")
    return review


async def decide(session: AsyncSession, finding_id: int, change: FindingUpdate) -> Finding:
    """Apply a person's decision or edit, and keep a record of it."""
    review_id = select(Finding.review_id).where(Finding.id == finding_id).scalar_subquery()
    # A write first: it takes the lock, so posting cannot start while this is going on.
    unlocked = await session.scalar(
        update(Review)
        .where(Review.id == review_id, Review.publish_status.is_(None))
        .values(attempts=Review.attempts)
        .returning(Review.id)
    )
    finding = await session.get(Finding, finding_id)
    if finding is None:
        raise NotFoundError("There is no finding with this id.")
    if unlocked is None:
        raise LockedError("This review has been sent to GitHub, so its findings cannot change.")

    changes = {}
    for name, value in change.edits().items():
        before = getattr(finding, name)
        if before != value:
            changes[name] = {"from": before, "to": value}
            setattr(finding, name, value)
    if change.status is not None:
        finding.status = change.status
    elif changes and finding.status == FindingStatus.REJECTED:
        finding.status = FindingStatus.PENDING
    if change.status is not None or changes or change.note:
        session.add(
            Decision(
                finding_id=finding.id,
                status=finding.status,
                reject_reason=change.reject_reason,
                note=change.note or None,
                changes=changes or None,
            )
        )
    await session.commit()
    return finding
