"""Reviews that nobody asked for: when one is queued, and when it must not start.

They cost money without a person deciding so, which is why they have rules of their own. A review
that is held back stays visible with the reason, and a person can start it.
"""

from datetime import timedelta

from sqlalchemy import ColumnElement, and_, delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.github.client import PullRequest, PullRequestRef
from app.models import AgentRun, Review, utcnow
from app.schemas import ReviewStatus

_WAITING = "Waiting for more commits"
_DAY = timedelta(hours=24)


def same_pull(ref: PullRequestRef) -> ColumnElement[bool]:
    """GitHub ignores case in names, and people type URLs by hand."""
    return and_(
        func.lower(Review.owner) == ref.owner.lower(),
        func.lower(Review.repo) == ref.repo.lower(),
        Review.pr_number == ref.number,
    )


async def drop_held(session: AsyncSession, ref: PullRequestRef) -> None:
    """Makes way for a new review. It also takes the write lock, so that what is read next in this
    transaction stays true: two events at once cannot both add a review."""
    await session.execute(
        delete(Review)
        .where(same_pull(ref), Review.status == ReviewStatus.HELD)
        .execution_options(synchronize_session=False)
    )


async def queue_review(
    session: AsyncSession, settings: Settings, ref: PullRequestRef, *, title: str, head_sha: str
) -> Review | None:
    """Returns None if this commit has a review already, for example when an event comes twice.

    The review waits a little, and each new commit starts the wait again, so that a series of
    pushes is reviewed once.
    """
    await drop_held(session, ref)
    not_before = utcnow() + timedelta(seconds=settings.auto_review_wait_seconds)
    queued = await session.scalar(
        select(Review).where(same_pull(ref), Review.status == ReviewStatus.QUEUED)
    )
    if queued is not None:
        if queued.automatic:
            queued.title, queued.head_sha, queued.not_before = title, head_sha, not_before
    elif await _review_of_commit(session, ref, head_sha) is None:
        queued = Review(
            owner=ref.owner,
            repo=ref.repo,
            pr_number=ref.number,
            title=title,
            head_sha=head_sha,
            automatic=True,
            not_before=not_before,
            stage=_WAITING,
        )
        session.add(queued)
    await session.commit()
    return queued


async def reason_to_hold(
    session: AsyncSession, settings: Settings, review: Review, pull: PullRequest
) -> str | None:
    """Checked just before the start, with what GitHub says now and not what the event said."""
    has_run = select(AgentRun.id).where(AgentRun.review_id == review.id).limit(1)
    if await session.scalar(has_run) is not None:
        return None  # It was allowed to start, and a restart cut it off.
    if not pull.is_open:
        return "The pull request is closed."
    if pull.is_draft:
        return "The pull request is a draft again."
    if pull.from_fork:
        return (
            "The pull request comes from a fork, so someone without write access to the "
            "repository may have opened it. Automatic reviews would let them spend your money."
        )
    earlier = await _review_of_commit(session, pull.ref, pull.head_sha, other_than=review.id)
    if earlier is not None:
        return f"This commit was already reviewed, in review {earlier}."
    spent = await _spent_today(session)
    if spent + settings.max_cost_usd > settings.auto_review_daily_cost_usd:
        return (
            f"Automatic reviews have cost ${spent:.2f} in the last 24 hours. Another one can cost "
            f"up to ${settings.max_cost_usd:.2f}, which would go past the daily limit of "
            f"${settings.auto_review_daily_cost_usd:.2f}."
        )
    return None


async def _review_of_commit(
    session: AsyncSession, ref: PullRequestRef, head_sha: str, *, other_than: int | None = None
) -> int | None:
    """A failed review does not count, so that a new event tries again."""
    done_or_going = [ReviewStatus.RUNNING, ReviewStatus.COMPLETED, ReviewStatus.PARTIAL]
    return await session.scalar(
        select(Review.id)
        .where(
            same_pull(ref),
            Review.head_sha == head_sha,
            Review.status.in_(done_or_going),
            Review.id != (other_than or 0),
        )
        .order_by(Review.id.desc())
        .limit(1)
    )


async def _spent_today(session: AsyncSession) -> float:
    total = (
        select(func.coalesce(func.sum(AgentRun.cost_usd), 0.0))
        .join(Review)
        .where(Review.automatic, AgentRun.started_at > utcnow() - _DAY)
    )
    return await session.scalar(total) or 0.0
