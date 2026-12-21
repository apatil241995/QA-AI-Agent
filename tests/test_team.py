"""A team of reviewers and a verifier, up to the stored review."""

import asyncio
import json
from collections.abc import AsyncIterator

import httpx2
import pytest

from app.agents.reviewer import CheckedFinding
from app.agents.verifier import Ruling, settle
from app.config import Settings
from app.schemas import FindingDraft
from tests.fakes import FakeGitHub, FakeTeam, _stream, answer, finding, reply, rulings, tool_use
from tests.test_app import URL, finished, github, serve

__all__ = ["github"]  # a fixture

INJECTION = finding(title="SQL injection", category="security", start_line=2, end_line=2)
CALLER = finding(title="Broken caller", path="app/views.py", start_line=6, end_line=6)


@pytest.fixture
def settings(settings: Settings) -> Settings:
    settings.review_mode = "team"
    return settings


async def review(settings: Settings, github: FakeGitHub, claude: FakeTeam) -> dict:
    async with serve(settings, github, claude) as client:
        created = await client.post("/api/reviews", json={"pr_url": URL})
        return await finished(client, created.json()["id"])


async def test_team_review(settings: Settings, github: FakeGitHub):
    again = {**CALLER, "title": "show() passes too few arguments"}
    made_up = finding(title="Points nowhere", path="app/nope.py")
    claude = FakeTeam(
        correctness=[answer([CALLER], summary="Adds tenants.")],
        security=[answer([INJECTION, made_up], summary="Another summary.")],
        performance=[answer([finding(title="Slow")])],
        cross_file=[
            reply(tool_use("read_file", {"path": "app/views.py"}), stop="tool_use"),
            answer([again]),
        ],
        verifier=[rulings((1, "duplicate", 4), (2, "real"), (3, "not_real"), (4, "real"))],
    )
    result = await review(settings, github, claude)

    assert (result["status"], result["summary"]) == ("completed", "Adds tenants.")
    roles = {run["id"]: run["role"] for run in result["agent_runs"]}
    assert sorted(roles.values()) == sorted(
        ["correctness", "security", "performance", "cross_file", "verifier"]
    )
    assert [
        (f["title"], roles[f["agent_run_id"]], f["severity"], f["confidence"], f["verification"])
        for f in result["findings"]
    ] == [
        ("SQL injection", "security", "medium", "low", "Checked 2."),
        ("show() passes too few arguments", "cross_file", "medium", "low", "Checked 4."),
    ]
    coverage = result["coverage"]
    assert [(r["title"], r["duplicate_of"], r["reason"]) for r in coverage["ruled_out"]] == [
        ("Broken caller", "show() passes too few arguments", "Checked 1."),
        ("Slow", None, "Checked 3."),
    ]
    assert len(coverage["dropped_findings"]) == 1
    assert result["cost_usd"] == pytest.approx(6 * 0.0014)

    # The reviewers differ only after the shared part. Otherwise none could use another's cache.
    first = [claude.asked(role)[0] for role in ("correctness", "security", "performance")]
    shared = [{**body, "messages": body["messages"][0]["content"][0]} for body in first]
    assert shared[0] == shared[1] == shared[2]
    assert shared[0]["messages"]["cache_control"] == {"type": "ephemeral"}
    # The verifier judges the findings without knowing who reported them.
    [asked] = claude.asked("verifier")
    listing = asked["messages"][0]["content"][1]["text"]
    assert "Finding 4: show() passes too few arguments" in listing
    assert "Points nowhere" not in listing
    assert "cross" not in listing
    assert asked["tools"] == first[0]["tools"]


async def test_other_reviewers_wait_until_the_cache_is_ready(
    settings: Settings, github: FakeGitHub
):
    waiting: list[int] = []
    everyone_asked = asyncio.Event()

    def find_nothing(body: dict) -> dict:
        if len(claude.requests) == 4:
            everyone_asked.set()
        return answer()

    class SlowAnswer(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            events = _stream(answer()).split(b"\n\n")
            await asyncio.sleep(0.1)
            waiting.append(len(claude.requests))
            yield b"\n\n".join(events[:2]) + b"\n\n"  # the first answer starts to arrive
            async with asyncio.timeout(10):  # the others must not wait for all of it
                await everyone_asked.wait()
            yield b"\n\n".join(events[2:])

    slow = httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=SlowAnswer())
    others = dict.fromkeys(("security", "performance", "cross_file"), find_nothing)
    claude = FakeTeam(correctness=[slow], **others)
    result = await review(settings, github, claude)
    assert result["status"] == "completed"
    assert waiting == [1]


async def test_one_failed_reviewer_makes_the_review_partial(settings: Settings, github: FakeGitHub):
    claude = FakeTeam(
        correctness=[reply(stop="refusal")],
        security=[answer([INJECTION], summary="From security.")],
        verifier=[rulings((1, "real"))],
    )
    result = await review(settings, github, claude)
    assert (result["status"], result["summary"]) == ("partial", "From security.")
    assert [f["title"] for f in result["findings"]] == ["SQL injection"]
    [reason] = result["coverage"]["incomplete"]
    assert "correctness reviewer failed: Claude declined" in reason


async def test_all_reviewers_failed(settings: Settings, github: FakeGitHub):
    def broken(body: dict) -> httpx2.Response:
        return httpx2.Response(500, json={"error": {"message": "oops"}})

    roles = ("correctness", "security", "performance", "cross_file")
    claude = FakeTeam(**dict.fromkeys(roles, broken))
    result = await review(settings, github, claude)
    assert result["status"] == "failed"
    assert result["error"].count("error (500)") == 1
    assert claude.asked("verifier") == []


async def test_findings_survive_a_failed_verifier(settings: Settings, github: FakeGitHub):
    claude = FakeTeam(security=[answer([INJECTION])], verifier=[reply(stop="refusal")])
    result = await review(settings, github, claude)
    assert result["status"] == "partial"
    [kept] = result["findings"]
    assert (kept["title"], kept["severity"], kept["verification"]) == (
        "SQL injection",
        "high",
        None,
    )
    assert "not double-checked" in result["coverage"]["incomplete"][0]


async def test_nothing_found_needs_no_verifier(settings: Settings, github: FakeGitHub):
    claude = FakeTeam()
    result = await review(settings, github, claude)
    assert (result["status"], result["findings"]) == ("completed", [])
    assert len(claude.requests) == 4


async def test_the_team_shares_one_cost_limit(settings: Settings, github: FakeGitHub):
    def never_done(body: dict) -> dict:
        if body["tool_choice"]["type"] == "none":
            return answer([INJECTION])
        return reply(tool_use("read_file", {"path": "app/views.py"}), stop="tool_use")

    settings.max_cost_usd = 0.04
    roles = ("correctness", "security", "performance", "cross_file")
    claude = FakeTeam(
        **dict.fromkeys(roles, never_done),
        verifier=[rulings((1, "real"), *((n, "duplicate", 1) for n in (2, 3, 4)))],
    )
    result = await review(settings, github, claude)
    assert result["status"] == "partial"
    assert sum("stopped early" in reason for reason in result["coverage"]["incomplete"]) == 4
    assert len(result["findings"]) == 1
    # Four separate limits of this size would have cost far more.
    assert 0.02 < result["cost_usd"] <= 0.04


def checked(number: int) -> CheckedFinding:
    draft = FindingDraft.model_validate(finding(title=f"F{number}"))
    return CheckedFinding(draft=draft, run_id=number, in_diff=True, snippet="")


@pytest.mark.parametrize(
    ("items", "kept", "ruled_out", "unchecked"),
    [
        ([(1, "real"), (2, "not_real"), (3, "duplicate", 1)], "F1", "F2 F3", ""),
        # No ruling, two rulings, or a ruling on something that does not exist.
        ([(1, "not_real"), (7, "not_real")], "F2 F3", "F1", "F2 F3"),
        ([(1, "not_real"), (1, "real"), (2, "real"), (3, "real")], "F1 F2 F3", "", "F1"),
        # Duplicates that lead nowhere must not make every copy disappear.
        ([(1, "duplicate", 2), (2, "duplicate", 1), (3, "real")], "F1 F2 F3", "", "F1 F2"),
        ([(1, "duplicate", 1), (2, "duplicate", 9), (3, "duplicate")], "F1 F2 F3", "", "F1 F2 F3"),
        # A chain of duplicates ends at the one that is kept, or goes with the one that is not.
        ([(1, "duplicate", 2), (2, "duplicate", 3), (3, "real")], "F3", "F1 F2", ""),
        ([(1, "duplicate", 2), (2, "duplicate", 3), (3, "not_real")], "", "F1 F2 F3", ""),
        # The original has no ruling, so it stays and its copy can go.
        ([(1, "duplicate", 2), (3, "real")], "F2 F3", "F1", "F2"),
    ],
)
def test_rulings_never_lose_a_finding(items, kept: str, ruled_out: str, unchecked: str):
    given = json.loads(rulings(*items)["content"][0]["text"])["rulings"]
    settled = settle([checked(n) for n in (1, 2, 3)], [Ruling.model_validate(r) for r in given])
    assert [f.draft.title for f in settled.kept] == kept.split()
    assert [r.finding.draft.title for r in settled.ruled_out] == ruled_out.split()
    assert [f.draft.title for f in settled.unchecked] == unchecked.split()
