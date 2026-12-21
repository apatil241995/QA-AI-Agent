"""Takes queued reviews from the database, one at a time.

The queue is the `reviews` table, so nothing is lost on a restart. This expects a single server
process: at startup, any review still marked as running is taken to be interrupted.
"""

import asyncio
import contextlib
import logging

from sqlalchemy import select, update

from app.agents.orchestrator import Orchestrator
from app.db import SessionFactory
from app.models import AgentRun, Review, utcnow
from app.schemas import ReviewStatus, RunStatus

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 3
_POLL_SECONDS = 5


class Worker:
    def __init__(self, sessions: SessionFactory, orchestrator: Orchestrator) -> None:
        self._sessions = sessions
        self._orchestrator = orchestrator
        self._wake = asyncio.Event()

    def wake(self) -> None:
        """Look for work now instead of at the next poll."""
        self._wake.set()

    async def run_forever(self) -> None:
        await self.recover()
        while True:
            self._wake.clear()
            try:
                review_id = await self.claim()
                if review_id is not None:
                    await self._orchestrator.run(review_id)
                    continue
            except Exception:
                logger.exception("The worker hit an error and will try again")
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_POLL_SECONDS):
                    await self._wake.wait()

    async def recover(self) -> None:
        """Put reviews that were cut off by a shutdown or crash back in the queue."""
        async with self._sessions.begin() as session:
            await session.execute(
                update(AgentRun)
                .where(AgentRun.status == RunStatus.RUNNING)
                .values(status=RunStatus.INTERRUPTED, finished_at=utcnow())
            )
            interrupted = Review.status == ReviewStatus.RUNNING
            await session.execute(
                update(Review)
                .where(interrupted, Review.attempts >= _MAX_ATTEMPTS)
                .values(
                    status=ReviewStatus.FAILED,
                    stage=None,
                    error=f"Interrupted {_MAX_ATTEMPTS} times. Submit the PR again to retry.",
                    finished_at=utcnow(),
                )
            )
            await session.execute(
                update(Review).where(interrupted).values(status=ReviewStatus.QUEUED, stage=None)
            )

    async def claim(self) -> int | None:
        """Mark the next queued review as running. Those a person asked for go first."""
        following = (
            select(Review.id)
            .where(
                Review.status == ReviewStatus.QUEUED,
                Review.not_before.is_(None) | (Review.not_before <= utcnow()),
            )
            .order_by(Review.automatic, Review.id)
            .limit(1)
            .scalar_subquery()
        )
        async with self._sessions.begin() as session:
            return await session.scalar(
                update(Review)
                .where(Review.id == following, Review.status == ReviewStatus.QUEUED)
                .values(
                    status=ReviewStatus.RUNNING,
                    attempts=Review.attempts + 1,
                    started_at=utcnow(),
                )
                .returning(Review.id)
            )
