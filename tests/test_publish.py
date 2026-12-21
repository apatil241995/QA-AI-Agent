"""Posting to GitHub happens once, with exactly what was approved, or not at all."""

import asyncio
from collections.abc import AsyncIterator

import pytest
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app import services
from app.config import Settings
from app.db import SessionFactory, create_engine, create_session_factory, migrate
from app.github.publisher import Publisher, PublishError
from app.models import AgentRun, Finding, Review
from app.schemas import FindingUpdate, ReviewStatus
from tests.fakes import FakeGitHub, finding

HEAD = "a" * 40


@pytest.fixture
async def sessions(settings: Settings) -> AsyncIterator[SessionFactory]:
    engine = create_engine(settings.resolved_database_url)
    await migrate(engine)
    yield create_session_factory(engine)
    await engine.dispose()


@pytest.fixture
def github() -> FakeGitHub:
    return FakeGitHub(head=HEAD, base="b" * 40)


@pytest.fixture
def publisher(sessions: SessionFactory, github: FakeGitHub) -> Publisher:
    return Publisher(sessions, github.client)


@pytest.fixture
async def review_id(sessions: SessionFactory) -> int:
    """A finished review: finding 1 approved, 2 approved outside the diff, 3 rejected."""
    async with sessions.begin() as session:
        review = Review(
            owner="octo", repo="app", pr_number=7, head_sha=HEAD, status=ReviewStatus.COMPLETED
        )
        run = AgentRun(role="reviewer", model="m", review=review)
        session.add(run)
        await session.flush()
        for title, status, in_diff in [
            ("First", "approved", True),
            ("Second", "approved", False),
            ("Third", "rejected", True),
        ]:
            extra = {"agent_run_id": run.id, "snippet": "", "status": status, "in_diff": in_diff}
            session.add(Finding(review_id=review.id, **finding(title=title), **extra))
    return review.id


async def load(sessions: SessionFactory, review_id: int) -> Review:
    async with sessions() as session:
        return await services.get_review(session, review_id)


async def test_posts_only_what_was_approved(sessions, github, publisher, review_id):
    url = await publisher.publish(review_id)
    [posted] = github.posted
    assert posted["event"] == "COMMENT"
    assert posted["commit_id"] == HEAD
    assert [c["path"] for c in posted["comments"]] == ["app/users.py"]
    assert "Second" in posted["body"]
    assert "Third" not in str(posted)
    review = await load(sessions, review_id)
    assert (review.publish_status, review.github_review_url) == ("posted", url)
    assert review.published_at is not None
    assert [f.status for f in review.findings] == ["published", "published", "rejected"]


async def test_two_clicks_post_once(github, publisher, review_id):
    results = await asyncio.gather(
        *(publisher.publish(review_id) for _ in range(5)), return_exceptions=True
    )
    assert len(github.posted) == 1
    assert sum(isinstance(result, str) for result in results) == 1
    with pytest.raises(PublishError, match="already been posted"):
        await publisher.publish(review_id)
    assert len(github.posted) == 1


async def test_lost_reply_is_found_and_not_posted_again(sessions, github, publisher, review_id):
    # Other reviews on the PR, enough to need a second page.
    github.posted = [{"body": None, "html_url": "other"} for _ in range(120)]
    github.post_outcomes = ["lost reply"]
    with pytest.raises(PublishError, match="not known whether"):
        await publisher.publish(review_id)
    assert (await load(sessions, review_id)).publish_status == "unconfirmed"

    url = await publisher.publish(review_id)
    assert len(github.posted) == 121
    assert url == github.posted[-1]["html_url"]
    assert (await load(sessions, review_id)).publish_status == "posted"


@pytest.mark.parametrize("outcome", ["lost request", "500", "502"])
async def test_lost_request_is_posted_on_the_second_try(github, publisher, review_id, outcome):
    github.post_outcomes = [outcome]
    with pytest.raises(PublishError):
        await publisher.publish(review_id)
    # The library would retry a server error by itself, which must not happen here.
    assert [r.method for r in github.requests].count("POST") == 1
    await publisher.publish(review_id)
    assert len(github.posted) == 1


async def test_restart_while_posting(sessions, github, publisher, review_id):
    async with sessions.begin() as session:
        review = await session.get_one(Review, review_id)
        review.publish_status, review.publish_key = "posting", "k" * 32
    github.posted = [{"body": f"x <!-- pr-review-agent:{'k' * 32} -->", "html_url": "found"}]
    with pytest.raises(PublishError, match="right now"):
        await publisher.publish(review_id)
    await publisher.recover()
    assert await publisher.publish(review_id) == "found"
    assert len(github.posted) == 1


async def test_failed_check_after_a_lost_reply_stays_unconfirmed(
    sessions, github, publisher, review_id
):
    github.post_outcomes = ["lost reply"]
    with pytest.raises(PublishError):
        await publisher.publish(review_id)
    github.status = 404
    with pytest.raises(PublishError):
        await publisher.publish(review_id)
    assert (await load(sessions, review_id)).publish_status == "unconfirmed"
    github.status = 200
    await publisher.publish(review_id)
    assert len(github.posted) == 1


async def test_new_commits_block_posting(sessions, github, publisher, review_id):
    github.pull["head"]["sha"] = "c" * 40
    with pytest.raises(PublishError, match="new commits"):
        await publisher.publish(review_id)
    assert github.posted == []
    # Nothing was sent, so the findings can still be changed.
    assert (await load(sessions, review_id)).publish_status is None


async def test_refused_inline_comments_move_to_the_summary(sessions, github, publisher, review_id):
    github.post_outcomes = ["422"]
    await publisher.publish(review_id)
    [posted] = github.posted
    assert posted["comments"] == []
    assert "First" in posted["body"]
    assert "Second" in posted["body"]
    assert "in the summary" in (await load(sessions, review_id)).publish_message


async def test_refused_permission_is_explained(sessions, github, publisher, review_id):
    github.post_outcomes = ["403"]
    with pytest.raises(PublishError, match="read and write"):
        await publisher.publish(review_id)
    assert (await load(sessions, review_id)).publish_status is None


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["approved", "pending", "pending"], "2 findings still need a decision"),
        (["rejected", "rejected", "rejected"], "no approved findings"),
    ],
)
async def test_not_ready(sessions, github, publisher, review_id, statuses, expected):
    async with sessions.begin() as session:
        findings = await session.scalars(select(Finding).order_by(Finding.id))
        for item, status in zip(findings, statuses, strict=True):
            item.status = status
    with pytest.raises(PublishError, match=expected):
        await publisher.publish(review_id)
    assert github.requests == []
    assert (await load(sessions, review_id)).publish_status is None


async def test_findings_are_locked_once_sent(sessions, github, publisher, review_id):
    github.post_outcomes = ["lost reply"]
    with pytest.raises(PublishError):
        await publisher.publish(review_id)
    async with sessions() as session:
        with pytest.raises(services.LockedError):
            await services.decide(session, 1, FindingUpdate(status="pending"))


async def test_decisions_keep_a_full_history(sessions, review_id):
    steps = [
        FindingUpdate(status="rejected", reject_reason="intended", note="By design"),
        FindingUpdate(title="Better title", replacement_code="x = 1"),
        FindingUpdate(status="approved", title="Better title"),
        FindingUpdate(),
    ]
    for step in steps:
        async with sessions() as session:
            await services.decide(session, 1, step)
    async with sessions() as session:
        item = await session.scalar(
            select(Finding).where(Finding.id == 1).options(selectinload(Finding.decisions))
        )
    assert (item.status, item.title, item.replacement_code) == ("approved", "Better title", "x = 1")
    assert [(d.status, d.reject_reason, d.note, d.changes) for d in item.decisions] == [
        ("rejected", "intended", "By design", None),
        # Editing a rejected finding reopens it.
        (
            "pending",
            None,
            None,
            {
                "title": {"from": "First", "to": "Better title"},
                "replacement_code": {"from": None, "to": "x = 1"},
            },
        ),
        ("approved", None, None, None),
    ]
