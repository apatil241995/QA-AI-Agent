"""The GitHub App: which token each job gets, missed events, and the setup check."""

import asyncio
import contextlib
from pathlib import Path

import httpx2
import pytest
from pydantic import ValidationError

from app.check import check
from app.config import Settings
from app.github.app import GitHubApp, keep_redelivering
from app.github.client import GitHubClient, GitHubError, PostUnconfirmed, PullRequestRef
from tests.fakes import FakeApp, FakeGitHub, app_key

REF = PullRequestRef("octo", "app", 7)
ELSEWHERE = PullRequestRef("other", "repo", 1)


@pytest.fixture
def github() -> FakeGitHub:
    return FakeGitHub(head="a" * 40, base="b" * 40)


def client_with(fake: FakeApp, github: FakeGitHub) -> GitHubClient:
    transport = httpx2.MockTransport(github._handle)
    return GitHubClient("personal", app=fake.app, transport=transport)


async def test_each_job_gets_a_token_for_only_that_job(github: FakeGitHub):
    fake = FakeApp()
    client = client_with(fake, github)
    await client.get_pull_request(REF)
    assert await client.clone_token(REF) == "app-token-2"
    await client.create_review(REF, commit="a" * 40, body="x", comments=[])
    assert fake.issued == [
        {"repositories": ["app"], "permissions": {"contents": "read", "pull_requests": "read"}},
        {"repositories": ["app"], "permissions": {"contents": "read"}},
        {"repositories": ["app"], "permissions": {"pull_requests": "write"}},
    ]
    used = [request.headers["authorization"].split()[-1] for request in github.requests]
    assert used == ["app-token-1", "app-token-1", "app-token-3"]


async def test_personal_token_where_the_app_is_not_installed(github: FakeGitHub):
    fake = FakeApp()
    client = client_with(fake, github)
    await client.get_pull_request(ELSEWHERE)
    assert await client.clone_token(ELSEWHERE) == "personal"
    assert fake.issued == []
    assert github.requests[0].headers["authorization"].endswith("personal")


@pytest.mark.parametrize(
    ("status", "expected"), [(401, "GITHUB_APP_ID"), (403, "suspended"), (422, "permission")]
)
async def test_app_problems_are_explained(github: FakeGitHub, status: int, expected: str):
    fake = FakeApp()
    fake.status = status
    client = client_with(fake, github)
    with pytest.raises(GitHubError, match=expected):
        await client.get_pull_request(REF)
    # Nothing was sent, so this must not count as a post with an unknown outcome.
    with pytest.raises(GitHubError, match=expected) as error:
        await client.create_review(REF, commit="a" * 40, body="x", comments=[])
    assert not isinstance(error.value, PostUnconfirmed)
    assert github.requests == []


async def test_the_pull_request_is_always_looked_up_fresh(github: FakeGitHub):
    assert await github.client.get_head_sha(REF) == "a" * 40
    github.pull["head"]["sha"] = "c" * 40
    assert await github.client.get_head_sha(REF) == "c" * 40


@pytest.mark.parametrize(
    ("head_repo", "from_fork"), [({"id": 1}, False), ({"id": 2}, True), (None, True)]
)
async def test_forks_are_recognised(github: FakeGitHub, head_repo, from_fork: bool):
    github.pull["head"]["repo"] = head_repo
    assert (await github.client.get_pull_request(REF)).from_fork is from_fork


async def test_only_missed_events_are_sent_again():
    fake = FakeApp()
    never_arrived = fake.delivery("a", 502)
    fake.delivery("b", 202)
    fake.delivery("b", 502)
    fake.delivery("c", 502, event="push")
    for _ in range(5):
        fake.delivery("hopeless", 502)
    # Far enough down the list to be on the second page.
    for number in range(100):
        fake.delivery(f"fine-{number}", 200)
    second_page = fake.delivery("d", 401, days_ago=2)
    fake.delivery("too old", 502, days_ago=4)

    assert await fake.app.redeliver_missed() == 2
    assert fake.redelivered == [never_arrived["id"], second_page["id"]]


async def test_looking_for_missed_events_survives_problems():
    fake = FakeApp()
    fake.delivery("a", 502)
    fake.status = 401
    task = asyncio.create_task(keep_redelivering(fake.app, every_seconds=0))
    async with asyncio.timeout(5):
        await fake.requested.wait()
        fake.status = 200
        for _ in range(2):  # the second request after this belongs to a later round
            fake.requested.clear()
            await fake.requested.wait()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert fake.redelivered


def test_key_file_problems(tmp_path: Path):
    path = tmp_path / "app.pem"
    settings = Settings(_env_file=None, github_app_id="123", github_app_private_key_path=path)
    with pytest.raises(GitHubError, match="cannot read"):
        GitHubApp.from_settings(settings)
    path.write_text("not a key")
    with pytest.raises(GitHubError, match="not a private key"):
        GitHubApp.from_settings(settings)
    path.write_text(app_key()[0])
    assert GitHubApp.from_settings(settings) is not None
    assert GitHubApp.from_settings(Settings(_env_file=None)) is None


def test_repositories_are_read_from_one_line(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "s" * 16)
    monkeypatch.setenv("AUTO_REVIEW_REPOS", "Octo/App, octo/web")
    assert Settings(_env_file=None).auto_review_repos == {"octo/app", "octo/web"}


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({"auto_review_repos": "octo/app"}, "needs GITHUB_WEBHOOK_SECRET"),
        ({"auto_review_repos": "octo", "github_webhook_secret": "s" * 16}, "owner/repo"),
        ({"github_webhook_secret": "short"}, "at least 16"),
        ({"github_app_id": "1"}, "together"),
    ],
)
def test_settings_that_cannot_work(values: dict, expected: str):
    with pytest.raises(ValidationError, match=expected):
        Settings(_env_file=None, **values)


async def problems(settings: Settings, fake: FakeApp | None) -> list[str]:
    results = [item async for item in check(settings, fake.app if fake else None)]
    return [text for fine, text in results if not fine]


async def test_check_finds_what_is_missing():
    ready = Settings(_env_file=None, auto_review_repos="octo/app", github_webhook_secret="s" * 16)
    fake = FakeApp()
    fake.delivery("a", 202)
    assert await problems(ready, fake) == []

    fake = FakeApp()
    fake.details["permissions"]["pull_requests"] = "read"
    fake.details["events"] = []
    fake.webhook_url = "https://reviews.example/"
    fake.delivery("a", 401)
    found = await problems(ready.model_copy(update={"auto_review_repos": {"octo/web"}}), fake)
    for part in ("pull_requests: needs write, has read", "Subscribed", "URL", "octo/web"):
        assert any(part in text for text in found), part
    assert "secrets differ" in found[-1]
    assert len(await problems(Settings(_env_file=None), None)) == 3
