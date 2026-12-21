"""The whole service: submit a PR URL over HTTP, get findings back."""

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import select

from app.config import Settings
from app.db import create_engine, create_session_factory, migrate
from app.github.client import PullRequestRef
from app.main import create_app
from app.models import AgentRun, Base, Review
from app.schemas import ReviewStatus
from app.worker import Worker
from tests.conftest import PASSWORD, PY_BASE, PY_HEAD
from tests.fakes import (
    FakeClaude,
    FakeGitHub,
    FakeOpenAI,
    GitRepo,
    answer,
    finding,
    reply,
    tool_use,
)

URL = "https://github.com/octo/app/pull/7"
TOKEN = {"authorization": f"Bearer {PASSWORD}"}


@pytest.fixture
def github(repo: GitRepo, monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    base, head = repo.commit(PY_BASE), repo.commit(PY_HEAD)
    monkeypatch.setattr(PullRequestRef, "clone_url", str(repo.path))
    return FakeGitHub(head=head, base=base)


@contextlib.asynccontextmanager
async def serve(
    settings: Settings, github: FakeGitHub, claude: FakeClaude | FakeOpenAI
) -> AsyncIterator[httpx2.AsyncClient]:
    app = create_app(settings, github=github.client, llm=claude.client)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app), base_url="http://localhost", headers=TOKEN
        ) as client,
    ):
        yield client


async def finished(client: httpx2.AsyncClient, review_id: int) -> dict:
    async with asyncio.timeout(60):
        while True:
            review = (await client.get(f"/api/reviews/{review_id}")).json()
            if review["status"] not in {"queued", "running"}:
                return review
            await asyncio.sleep(0.02)


async def test_review_from_url_to_findings(settings: Settings, github: FakeGitHub):
    claude = FakeClaude(
        reply(tool_use("read_file", {"path": "app/views.py"}), stop="tool_use"),
        answer(
            [
                finding(title="SQL injection", category="security", start_line=2, end_line=2),
                finding(title="Broken caller", path="app/views.py", start_line=6, end_line=6),
                finding(title="Made up", path="app/nope.py"),
                finding(title="Bad lines", start_line=90, end_line=91),
            ],
            summary="Adds tenants.",
        ),
    )
    async with serve(settings, github, claude) as client:
        created = await client.post("/api/reviews", json={"pr_url": URL})
        assert created.status_code == 202
        review = await finished(client, created.json()["id"])
        assert [r["id"] for r in (await client.get("/api/reviews")).json()] == [review["id"]]

    assert review["status"] == "completed", review["error"]
    assert review["summary"] == "Adds tenants."
    assert [(f["title"], f["in_diff"], f["status"]) for f in review["findings"]] == [
        ("SQL injection", True, "pending"),
        ("Broken caller", False, "pending"),
    ]
    assert "    2     return db.execute(f" in review["findings"][0]["snippet"]
    assert len(review["coverage"]["dropped_findings"]) == 2
    assert review["coverage"]["reviewed_files"] == ["app/users.py"]
    assert review["cost_usd"] == pytest.approx(0.0028)
    [run] = review["agent_runs"]
    assert (run["status"], run["turns"]) == ("completed", 2)
    # The tool really read the caller, and the checkout is gone afterwards.
    assert "find_user(db, user_id)" in claude.requests[1]["messages"][2]["content"][0]["content"]
    assert list((settings.data_dir / "workspaces").iterdir()) == []


@pytest.mark.parametrize("claude_reply", [reply(stop="refusal"), httpx2.Response(500, json={})])
async def test_failed_agent_is_not_a_clean_review(
    settings: Settings, github: FakeGitHub, claude_reply
):
    async with serve(settings, github, FakeClaude(claude_reply)) as client:
        created = await client.post("/api/reviews", json={"pr_url": URL})
        review = await finished(client, created.json()["id"])
    assert review["status"] == "failed"
    assert review["error"]
    assert review["summary"] is None


async def test_skipped_code_makes_a_review_partial(settings: Settings, github: FakeGitHub):
    settings.max_indexed_files = 1
    async with serve(settings, github, FakeClaude(answer())) as client:
        created = await client.post("/api/reviews", json={"pr_url": URL})
        review = await finished(client, created.json()["id"])
    assert review["status"] == "partial"
    assert review["coverage"]["incomplete"]


async def test_github_errors_reach_the_user(settings: Settings, github: FakeGitHub):
    github.status = 404
    async with serve(settings, github, FakeClaude()) as client:
        created = await client.post("/api/reviews", json={"pr_url": URL})
        review = await finished(client, created.json()["id"])
    assert review["status"] == "failed"
    assert "octo/app#7 was not found" in review["error"]


@pytest.mark.parametrize("config_dir_is_set", [True, False])
async def test_missing_claude_credentials_fail_the_review_and_not_the_server(
    settings: Settings,
    github: FakeGitHub,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_dir_is_set: bool,
):
    for name in [name for name in os.environ if name.startswith("ANTHROPIC_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    if config_dir_is_set:
        monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "nothing-here"))
    app = create_app(settings, github=github.client)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app), base_url="http://localhost", headers=TOKEN
        ) as client,
    ):
        created = await client.post("/api/reviews", json={"pr_url": URL})
        review = await finished(client, created.json()["id"])
    assert review["status"] == "failed"
    assert "ant auth login" in review["error"]


async def test_api_input_checks(settings: Settings, github: FakeGitHub):
    async with serve(settings, github, FakeClaude()) as client:
        assert (await client.get("/healthz")).json() == {"status": "ok"}
        assert (await client.get("/api/reviews/99")).status_code == 404
        bad = await client.post("/api/reviews", json={"pr_url": "https://example.com"})
        assert bad.status_code == 422
        # A web page can send text/plain across origins without asking first.
        body = f'{{"pr_url": "{URL}"}}'
        sneaky = await client.post(
            "/api/reviews", content=body, headers={"content-type": "text/plain"}
        )
        assert sneaky.status_code == 422
        rebound = await client.get("/healthz", headers={"host": "evil.example"})
        assert rebound.status_code == 400


async def test_same_pr_is_not_queued_twice(settings: Settings, github: FakeGitHub):
    release = asyncio.Event()

    class SlowOrchestrator:
        async def run(self, review_id: int) -> None:
            await release.wait()

    app = create_app(settings, github=github.client, llm=FakeClaude().client)
    async with app.router.lifespan_context(app):
        app.state.worker._orchestrator = SlowOrchestrator()
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app), base_url="http://localhost", headers=TOKEN
        ) as client:
            first = await client.post("/api/reviews", json={"pr_url": URL})
            second = await client.post("/api/reviews", json={"pr_url": f"{URL}/files"})
    assert (first.status_code, second.status_code) == (202, 200)
    assert first.json()["id"] == second.json()["id"]


async def test_interrupted_reviews_resume_after_a_restart(settings: Settings, github: FakeGitHub):
    engine = create_engine(settings.resolved_database_url)
    await migrate(engine)
    sessions = create_session_factory(engine)
    common = {"owner": "octo", "repo": "app", "status": ReviewStatus.RUNNING}
    async with sessions.begin() as session:
        session.add(
            Review(
                **common,
                pr_number=7,
                attempts=1,
                agent_runs=[AgentRun(role="reviewer", model="m", cost_usd=1.0)],
            )
        )
        session.add(Review(**common, pr_number=8, attempts=3))
    await engine.dispose()

    async with serve(settings, github, FakeClaude(answer(summary="Second try."))) as client:
        resumed, given_up = await finished(client, 1), await finished(client, 2)

    assert resumed["status"] == "completed"
    assert resumed["summary"] == "Second try."
    assert [run["status"] for run in resumed["agent_runs"]] == ["interrupted", "completed"]
    assert given_up["status"] == "failed"
    assert "Interrupted 3 times" in given_up["error"]


async def test_restarts_cannot_spend_past_the_limit(settings: Settings, github: FakeGitHub):
    engine = create_engine(settings.resolved_database_url)
    await migrate(engine)
    sessions = create_session_factory(engine)
    async with sessions.begin() as session:
        spent = AgentRun(role="reviewer", model="m", cost_usd=settings.max_cost_usd)
        session.add(Review(owner="octo", repo="app", pr_number=7, agent_runs=[spent]))
    claude = FakeClaude()
    async with serve(settings, github, claude) as client:
        review = await finished(client, 1)
    assert review["status"] == "failed"
    assert "cost limit" in review["error"]
    assert claude.requests == []
    await engine.dispose()


async def test_worker_survives_unexpected_errors(settings: Settings):
    engine = create_engine(settings.resolved_database_url)
    await migrate(engine)
    sessions = create_session_factory(engine)
    async with sessions.begin() as session:
        session.add_all(Review(owner="o", repo="r", pr_number=n) for n in (1, 2))
    seen: list[int] = []

    class Flaky:
        async def run(self, review_id: int) -> None:
            seen.append(review_id)
            if len(seen) == 1:
                worker.wake()
                raise RuntimeError("boom")
            done.set()

    done = asyncio.Event()
    worker = Worker(sessions, Flaky())
    task = asyncio.create_task(worker.run_forever())
    async with asyncio.timeout(10):
        await done.wait()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert seen == [1, 2]
    await engine.dispose()


async def test_migrations_match_the_models(settings: Settings):
    engine = create_engine(settings.resolved_database_url)
    await migrate(engine)

    def differences(connection) -> list:
        return compare_metadata(MigrationContext.configure(connection), Base.metadata)

    async with engine.connect() as connection:
        assert await connection.run_sync(differences) == []
        assert (await connection.execute(select(AgentRun.id))).all() == []
    await engine.dispose()
