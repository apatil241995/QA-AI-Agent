"""Reviews that start by themselves. They spend money and come from outside, so most of these
tests are about what must not happen."""

import asyncio
import contextlib
import hashlib
import hmac
import json
from collections.abc import AsyncIterator
from datetime import timedelta
from types import SimpleNamespace

import httpx2
import pytest
from sqlalchemy import select

from app.config import Settings
from app.db import SessionFactory
from app.main import create_app
from app.models import AgentRun, Decision, Finding, Review, utcnow
from app.worker import Worker
from tests.fakes import FakeClaude, FakeGitHub, answer, finding
from tests.test_app import TOKEN, URL, finished, github

__all__ = ["github"]

SECRET = "a-long-enough-secret"
PATH = "/webhooks/github"


@pytest.fixture
def settings(settings: Settings) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=settings.data_dir,
        app_password=settings.app_password,
        github_webhook_secret=SECRET,
        auto_review_repos="octo/app",
        auto_review_wait_seconds=0,
    )


def event(action: str = "opened", sha: str = "a" * 40, **pull: object) -> dict:
    return {
        "action": action,
        "number": 7,
        "pull_request": {
            "html_url": "https://github.com/Octo/app/pull/7",
            "title": "Change users",
            "draft": False,
            "user": {"login": "octocat"},
            "head": {"sha": sha},
            **pull,
        },
    }


def signed(body: dict | bytes, kind: str = "pull_request", secret: str = SECRET) -> dict:
    """The arguments for a request the way GitHub sends it, under the public host name."""
    content = body if isinstance(body, bytes) else json.dumps(body).encode()
    digest = hmac.new(secret.encode(), content, hashlib.sha256).hexdigest()
    headers = {
        "host": "reviews.example",
        "x-github-event": kind,
        "x-hub-signature-256": f"sha256={digest}",
    }
    return {"content": content, "headers": headers}


class Server(SimpleNamespace):
    client: httpx2.AsyncClient  # without the password, like GitHub
    sessions: SessionFactory
    worker: Worker

    async def send(self, *args, **kwargs) -> dict:
        response = await self.client.post(PATH, **signed(event(*args, **kwargs)))
        assert response.status_code in {200, 202}, response.text
        return response.json()

    async def reviews(self) -> list[Review]:
        async with self.sessions() as session:
            return list(await session.scalars(select(Review).order_by(Review.id)))

    async def add(self, **values: object) -> int:
        async with self.sessions.begin() as session:
            review = Review(**{"owner": "octo", "repo": "app", "pr_number": 7} | values)
            session.add(review)
        return review.id


@contextlib.asynccontextmanager
async def serve(
    settings: Settings,
    github: FakeGitHub,
    claude: FakeClaude | None = None,
    *,
    working: bool = True,
    labelling: str | None = None,
) -> AsyncIterator[Server]:
    """With `working` off, reviews stay in the queue, so a test can look at it."""
    anthropic = (claude or FakeClaude()).client
    app = create_app(settings, github=github.client, anthropic=anthropic, labelling=labelling)
    with pytest.MonkeyPatch.context() as patch:
        if not working:
            patch.setattr(Worker, "run_forever", Worker.recover)
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app), base_url="http://localhost"
            ) as client,
        ):
            yield Server(client=client, sessions=app.state.sessions, worker=app.state.worker)


async def settle(server: Server, review_id: int = 1) -> dict:
    server.client.headers.update(TOKEN)
    return await finished(server.client, review_id)


async def test_an_opened_pr_is_reviewed_and_nothing_is_posted(settings, github: FakeGitHub):
    claude = FakeClaude(answer([finding()]))
    async with serve(settings, github, claude) as server:
        response = await server.client.post(PATH, **signed(event()))
        assert (response.status_code, response.json()["result"]) == (202, "queued")
        review = await settle(server)
    assert (review["status"], review["automatic"]) == ("completed", True)
    assert review["head_sha"] == github.pull["head"]["sha"]
    # The finding waits for a person.
    assert [item["status"] for item in review["findings"]] == ["pending"]
    assert {request.method for request in github.requests} == {"GET"}


async def test_only_github_can_start_a_review(settings, github):
    good = signed(event())
    forged = [
        {**good, "headers": {**good["headers"], "x-hub-signature-256": value}}
        for value in ("", "sha256=", "sha256=" + "0" * 64, "sha1=" + "0" * 40, "é")
    ]
    async with serve(settings, github, working=False) as server:
        for request in [
            *forged,
            {**good, "content": good["content"].replace(b"opened", b"OPENED")},
            signed(event(), secret="another-long-secret"),
            signed(event(), secret=""),
        ]:
            headers = {k: v.encode() for k, v in request["headers"].items()}
            response = await server.client.post(PATH, content=request["content"], headers=headers)
            assert response.status_code == 401
        missing = {"host": "reviews.example", "x-github-event": "pull_request"}
        response = await server.client.post(PATH, content=good["content"], headers=missing)
        assert response.status_code == 401
        assert await server.reviews() == []


async def test_without_a_secret_there_is_no_webhook(settings, github):
    off = settings.model_copy(update={"github_webhook_secret": None})
    async with serve(off, github, working=False) as server:
        for secret in (SECRET, ""):
            response = await server.client.post(PATH, **signed(event(), secret=secret))
            assert response.status_code == 404
        assert await server.reviews() == []


async def test_an_evaluation_accepts_no_events(settings, github):
    async with serve(settings, github, labelling="run") as server:
        assert (await server.client.post(PATH, **signed(event()))).status_code == 403
        assert await server.reviews() == []


async def test_the_public_host_name_reaches_nothing_else(settings, github):
    outside = {"host": "reviews.example", **TOKEN}
    async with serve(settings, github, working=False) as server:
        for path in (
            "/",
            "/login",
            "/api/reviews",
            "/healthz",
            "/docs",
            "/openapi.json",
            "/static/style.css",
            f"{PATH}/",
            f"{PATH}/../../login",
            "//webhooks/github",
        ):
            assert (await server.client.get(path, headers=outside)).status_code == 400, path
        posted = await server.client.post("/api/reviews", json={"pr_url": URL}, headers=outside)
        assert posted.status_code == 400
        # It answers, and has no page to show.
        assert (await server.client.get(PATH, headers=outside)).status_code == 405


async def test_huge_requests_are_cut_off(settings, github):
    sent: list[int] = []

    async def endless() -> AsyncIterator[bytes]:
        for _ in range(1000):
            sent.append(1)
            yield b"x" * 100_000

    async with serve(settings, github, working=False) as server:
        headers = signed(event())["headers"]
        response = await server.client.post(PATH, content=endless(), headers=headers)
        assert response.status_code == 413
    # It stopped reading at the limit of 5 MB.
    assert len(sent) == 51


@pytest.mark.parametrize(
    ("body", "kind", "expected"),
    [
        ({"zen": "Hi"}, "ping", "connected"),
        ({"ref": "main"}, "push", "ignored"),
        (event("closed"), "pull_request", "ignored"),
        (event("labeled"), "pull_request", "ignored"),
        (event(draft=True), "pull_request", "ignored"),
        (event(user={"login": "dependabot[bot]"}), "pull_request", "ignored"),
        (event(html_url="https://github.com/octo/other/pull/7"), "pull_request", "ignored"),
        (event(html_url="https://github.com/octo/app-2/pull/7"), "pull_request", "ignored"),
    ],
)
async def test_events_that_start_nothing(settings, github, body: dict, kind: str, expected: str):
    async with serve(settings, github, working=False) as server:
        response = await server.client.post(PATH, **signed(body, kind))
        assert (response.status_code, response.json()["result"]) == (200, expected)
        assert await server.reviews() == []


@pytest.mark.parametrize(
    "body", [b"payload=%7B%7D", b"[]", event(html_url="https://ghe.example/octo/app/pull/7")]
)
async def test_events_that_make_no_sense(settings, github, body):
    async with serve(settings, github, working=False) as server:
        assert (await server.client.post(PATH, **signed(body))).status_code == 422


async def test_a_series_of_pushes_is_reviewed_once(settings, github):
    settings.auto_review_wait_seconds = 60
    async with serve(settings, github, working=False) as server:
        await server.send("opened", "1" * 40)
        [first] = await server.reviews()
        assert first.not_before > utcnow() + timedelta(seconds=50)
        assert await server.worker.claim() is None
        await server.send("synchronize", "2" * 40)
        # The same event a second time, and several at once.
        await asyncio.gather(*(server.send("synchronize", "3" * 40) for _ in range(5)))
        [last] = await server.reviews()
    assert (last.id, last.head_sha) == (first.id, "3" * 40)
    assert last.not_before > first.not_before


async def test_events_at_the_same_moment_make_one_review(settings, github):
    async with serve(settings, github, working=False) as server:
        await asyncio.gather(*(server.send("opened", str(n) * 40) for n in range(8)))
        assert len(await server.reviews()) == 1


@pytest.mark.parametrize(
    ("status", "head_sha", "expected"),
    [
        ("running", "1" * 40, "ignored"),
        ("completed", "1" * 40, "ignored"),
        ("partial", "1" * 40, "ignored"),
        # What failed is tried again, and a new commit is always new.
        ("failed", "1" * 40, "queued"),
        ("running", "0" * 40, "queued"),
        ("completed", "0" * 40, "queued"),
    ],
)
async def test_a_commit_is_reviewed_once(settings, github, status, head_sha, expected):
    async with serve(settings, github, working=False) as server:
        await server.add(status=status, head_sha=head_sha)
        assert (await server.send("synchronize", "1" * 40))["result"] == expected
        assert len(await server.reviews()) == (2 if expected == "queued" else 1)


async def test_people_go_first(settings, github):
    async with serve(settings, github, working=False) as server:
        automatic = await server.add(automatic=True)
        person = await server.add(pr_number=8)
        assert await server.worker.claim() == person
        assert await server.worker.claim() == automatic


async def test_a_person_does_not_have_to_wait(settings, github):
    settings.auto_review_wait_seconds = 600
    async with serve(settings, github, working=False) as server:
        await server.send()
        assert await server.worker.claim() is None
        await server.client.post("/api/reviews", json={"pr_url": URL}, headers=TOKEN)
        [review] = await server.reviews()
        # From now on it is theirs, so the rules for automatic reviews do not apply.
        assert (review.automatic, review.stage) == (False, None)
        assert await server.worker.claim() == review.id


def close(github: FakeGitHub) -> None:
    github.pull["state"] = "closed"


def make_draft(github: FakeGitHub) -> None:
    github.pull["draft"] = True


def fork(github: FakeGitHub) -> None:
    github.pull["head"]["repo"] = {"id": 2}


@pytest.mark.parametrize(
    ("change", "reason"), [(close, "closed"), (make_draft, "draft"), (fork, "from a fork")]
)
async def test_held_before_anything_is_spent(settings, github: FakeGitHub, change, reason):
    change(github)
    claude = FakeClaude(answer(summary="Started by hand."))
    async with serve(settings, github, claude) as server:
        await server.send()
        held = await settle(server)
        assert held["status"] == "held"
        assert reason in held["error"]
        assert claude.requests == []
        # A person can still have it reviewed. The held one makes way.
        created = await server.client.post("/api/reviews", json={"pr_url": URL})
        assert created.status_code == 202
        review = await settle(server, created.json()["id"])
        assert (review["status"], review["summary"]) == ("completed", "Started by hand.")
        assert len(await server.reviews()) == 1


@pytest.mark.parametrize(
    ("cost", "automatic", "hours_ago", "status"),
    [
        (15.01, True, 1, "held"),
        (15.0, True, 1, "completed"),
        (15.01, True, 25, "completed"),
        # What people start themselves is their decision and does not count.
        (15.01, False, 1, "completed"),
    ],
)
async def test_daily_limit(settings, github, cost, automatic, hours_ago, status):
    claude = FakeClaude(answer())
    async with serve(settings, github, claude, working=False) as server:
        when = utcnow() - timedelta(hours=hours_ago)
        run = AgentRun(role="reviewer", model="m", cost_usd=cost, started_at=when)
        await server.add(pr_number=1, automatic=automatic, status="completed", agent_runs=[run])
        await server.send()
        await server.worker._orchestrator.run(await server.worker.claim())
        review = (await server.reviews())[-1]
    assert review.status == status
    assert len(claude.requests) == (status == "completed")
    if status == "held":
        assert "$15.01" in review.error
        assert "$20.00" in review.error


async def test_a_commit_that_was_reviewed_in_the_meantime(settings, github: FakeGitHub):
    """The event named an older commit, so only the check before the start can notice."""
    claude = FakeClaude()
    async with serve(settings, github, claude, working=False) as server:
        done = await server.add(status="completed", head_sha=github.pull["head"]["sha"])
        await server.send(sha="1" * 40)
        await server.worker._orchestrator.run(await server.worker.claim())
        review = (await server.reviews())[-1]
    assert review.status == "held"
    assert f"in review {done}" in review.error
    assert claude.requests == []


async def test_a_new_event_replaces_a_held_review(settings, github):
    async with serve(settings, github, working=False) as server:
        held = await server.add(status="held", automatic=True, head_sha="1" * 40)
        await server.add(status="held", automatic=True, pr_number=8)
        assert (await server.send("reopened", "1" * 40))["result"] == "queued"
        queued = [review for review in await server.reviews() if review.pr_number == 7]
        assert [review.status for review in queued] == ["queued"]
        assert queued[0].id != held
        assert len(await server.reviews()) == 2


@pytest.mark.parametrize(("had_started", "status"), [(False, "held"), (True, "completed")])
async def test_a_restart_does_not_get_around_the_rules(settings, github, had_started, status):
    fork(github)
    runs = [AgentRun(role="reviewer", model="m", cost_usd=1.0)] if had_started else []
    async with serve(settings, github, working=False) as server:
        await server.add(automatic=True, status="running", attempts=1, agent_runs=runs)
    async with serve(settings, github, FakeClaude(answer())) as server:
        assert (await settle(server))["status"] == status


async def decided(server: Server, status: str, title: str, **values: object) -> None:
    async with server.sessions.begin() as session:
        review = Review(owner="Octo", repo="app", **{"pr_number": 7, "status": "completed"})
        run = AgentRun(role="reviewer", model="m", review=review)
        session.add(run)
        await session.flush()
        decision = [Decision(status=status, **values)] if values else []
        extra = {"snippet": "", "in_diff": True, "status": status, "decisions": decision}
        session.add(
            Finding(review_id=review.id, agent_run_id=run.id, **finding(title=title), **extra)
        )


async def test_agents_know_what_was_settled_before(settings, github):
    claude = FakeClaude(answer())
    async with serve(settings, github, claude, working=False) as server:
        await decided(server, "published", "Posted one")
        await decided(server, "rejected", "Meant one", reject_reason="intended", note="By design")
        await decided(server, "pending", "Open one")
        await decided(server, "approved", "Unsent one")
        await server.send()
        await server.worker._orchestrator.run(await server.worker.claim())
        review = (await server.reviews())[-1]
    prompt = claude.requests[0]["messages"][0]["content"][0]["text"]
    assert "- app/users.py:1 Posted one (posted)" in prompt
    assert "- app/users.py:1 Meant one (rejected as intended) Their note: By design" in prompt
    # These are not settled, so they have to be found again.
    assert "Open one" not in prompt
    assert "Unsent one" not in prompt
    assert review.coverage["not_repeated"] == 2


async def test_a_first_review_has_no_list_of_settled_findings(settings, github):
    claude = FakeClaude(answer())
    async with serve(settings, github, claude) as server:
        await server.send()
        await settle(server)
    assert "settled_findings" not in str(claude.requests[0])
