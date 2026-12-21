"""Post a review's approved findings to GitHub, once.

Posting cannot be undone, so the order of steps matters:
1. Mark the review as posting in the database. Only one request can do that, and from then on the
   findings cannot change.
2. If an earlier attempt ended without a clear answer, look for its marker on the PR.
3. Check that the PR has not changed, then post.
"""

import logging
import secrets

from sqlalchemy import select, update
from sqlalchemy.orm import selectinload

from app.db import SessionFactory
from app.github.client import (
    GitHubClient,
    GitHubError,
    PostRejected,
    PostUnconfirmed,
    PullRequestRef,
)
from app.github.markdown import MAX_BODY, ReviewPost, build_post
from app.models import Finding, Review, utcnow
from app.schemas import FindingStatus, PublishStatus

logger = logging.getLogger(__name__)

_INTERRUPTED = "Posting was interrupted, so it is not known whether the review reached GitHub."


class PublishError(Exception):
    """Why a review could not be posted, in words for the user."""


class Publisher:
    def __init__(self, sessions: SessionFactory, github: GitHubClient) -> None:
        self._sessions = sessions
        self._github = github

    async def recover(self) -> None:
        """After a restart, no post is in progress. Any that was has an unknown outcome."""
        async with self._sessions.begin() as session:
            await session.execute(
                update(Review)
                .where(Review.publish_status == PublishStatus.POSTING)
                .values(publish_status=PublishStatus.UNCONFIRMED, publish_message=_INTERRUPTED)
            )

    async def publish(self, review_id: int) -> str:
        """Returns the URL of the review on GitHub."""
        review, was_unconfirmed = await self._claim(review_id)
        ref = PullRequestRef(review.owner, review.repo, review.pr_number)
        approved = [f for f in review.findings if f.status == FindingStatus.APPROVED]
        # Until the PR has been searched, an earlier attempt may have succeeded.
        on_failure = PublishStatus.UNCONFIRMED if was_unconfirmed else None
        note = None
        try:
            url = None
            if was_unconfirmed:
                url = await self._github.find_review(ref, _marker(review))
                on_failure = None
            if url is None:
                url, note = await self._post(ref, review, approved)
        except PostUnconfirmed as error:
            message = f"{error} It is not known whether the review was posted."
            await self._release(review_id, PublishStatus.UNCONFIRMED, message)
            raise PublishError(message) from error
        except (GitHubError, PublishError) as error:
            await self._release(review_id, on_failure, str(error))
            raise PublishError(str(error)) from error
        except Exception:
            logger.exception("Posting review %s failed", review_id)
            await self._release(review_id, PublishStatus.UNCONFIRMED, _INTERRUPTED)
            raise
        await self._finish(review_id, url, note)
        return url

    async def _claim(self, review_id: int) -> tuple[Review, bool]:
        async with self._sessions.begin() as session:
            # A write first, so this transaction holds the lock before it reads anything.
            claimed = await session.scalar(
                update(Review)
                .where(
                    Review.id == review_id,
                    Review.publish_status.is_(None)
                    | (Review.publish_status == PublishStatus.UNCONFIRMED),
                )
                .values(attempts=Review.attempts)
                .returning(Review.id)
            )
            review = await session.scalar(
                select(Review)
                .where(Review.id == review_id)
                .options(selectinload(Review.findings))
                .execution_options(populate_existing=True)
            )
            if review is None:
                raise PublishError("There is no review with this id.")
            if claimed is None:
                raise PublishError(
                    "This review has already been posted."
                    if review.publish_status == PublishStatus.POSTED
                    else "This review is being posted right now."
                )
            check_ready(review.findings)
            was_unconfirmed = review.publish_status == PublishStatus.UNCONFIRMED
            review.publish_status = PublishStatus.POSTING
            review.publish_message = None
            review.publish_key = review.publish_key or secrets.token_hex(16)
        return review, was_unconfirmed

    async def _post(
        self, ref: PullRequestRef, review: Review, approved: list[Finding]
    ) -> tuple[str, str | None]:
        if await self._github.get_head_sha(ref) != review.head_sha:
            raise PublishError(
                "The PR has new commits since this review, so nothing was posted. Review it again."
            )
        commit = review.head_sha or ""
        post = build_post(review, approved, marker=_marker(review))
        check_size(post)
        comments = [comment.to_request() for comment in post.comments]
        try:
            url = await self._github.create_review(
                ref, commit=commit, body=post.body, comments=comments
            )
            return url, None
        except PostRejected:
            if not comments:
                raise
        # Most likely GitHub draws the diff differently and does not know one of the lines. It
        # rejects the whole review in that case, so nothing has been posted yet.
        post = build_post(review, approved, marker=_marker(review), inline=False)
        check_size(post)
        url = await self._github.create_review(ref, commit=commit, body=post.body, comments=[])
        return url, "GitHub did not accept the inline comments, so all findings are in the summary."

    async def _release(self, review_id: int, status: PublishStatus | None, message: str) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(Review)
                .where(Review.id == review_id)
                .values(publish_status=status, publish_message=message)
            )

    async def _finish(self, review_id: int, url: str, note: str | None) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(Review)
                .where(Review.id == review_id)
                .values(
                    publish_status=PublishStatus.POSTED,
                    publish_message=note,
                    github_review_url=url,
                    published_at=utcnow(),
                )
            )
            await session.execute(
                update(Finding)
                .where(Finding.review_id == review_id, Finding.status == FindingStatus.APPROVED)
                .values(status=FindingStatus.PUBLISHED)
            )


def check_ready(findings: list[Finding]) -> None:
    """A review is posted once, so every finding needs a decision first."""
    pending = sum(finding.status == FindingStatus.PENDING for finding in findings)
    if pending:
        noun = "finding still needs" if pending == 1 else "findings still need"
        raise PublishError(f"{pending} {noun} a decision.")
    if not any(finding.status == FindingStatus.APPROVED for finding in findings):
        raise PublishError("There are no approved findings to post.")


def check_size(post: ReviewPost) -> None:
    if any(len(text) > MAX_BODY for text in (post.body, *(c.body for c in post.comments))):
        raise PublishError("The review is too long for GitHub. Shorten or reject some findings.")


def _marker(review: Review) -> str:
    return f"<!-- pr-review-agent:{review.publish_key} -->"
