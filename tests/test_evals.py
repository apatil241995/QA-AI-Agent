"""The evaluation has to be right before its numbers mean anything."""

import asyncio
import json
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import httpx2
import pytest

from app import services
from app.config import Settings
from app.github.client import PullRequestRef
from app.main import create_app
from app.schemas import FindingUpdate
from evals.cases import Case, Known, Location, describe, load_cases, save_case
from evals.compare import Difference, compare
from evals.grade import grade_all, load_grades
from evals.label import learn, show_known_verdicts
from evals.runner import Budget, Run, RunError, review_all, start_run
from evals.score import ReviewScore, Verdict, report, score_run, wilson
from tests.conftest import PASSWORD, PY_BASE, PY_HEAD
from tests.fakes import FakeClaude, FakeTeam, GitRepo, answer, finding, reply, rulings

MODEL = "claude-opus-5-5"
BUG = Known(
    summary="show() still calls find_user() without the tenant",
    locations=[Location(path="app/views.py", start_line=6, end_line=6)],
    source="fixed in #8",
)


@pytest.fixture
def cases(repo: GitRepo, monkeypatch: pytest.MonkeyPatch) -> list[Case]:
    """The same change twice: once with a known bug and once labelled as sound."""
    monkeypatch.setattr(PullRequestRef, "clone_url", str(repo.path))
    base, head = repo.commit(PY_BASE), repo.commit(PY_HEAD)
    common = {"owner": "octo", "repo": "app", "base_branch": "main", "title": "T", "body": ""}
    pins = {"head_sha": head, "merge_base_sha": base}
    return [
        Case(id="app-7", language="python", number=7, bugs=[BUG], **common, **pins),
        Case(id="app-9", language="typescript", number=9, **common, **pins),
    ]


def matches(*known: str) -> dict:
    items = [{"finding": i, "reason": "Because.", "known": k} for i, k in enumerate(known, 1)]
    return reply({"type": "text", "text": json.dumps({"matches": items})})


def always(*replies: dict) -> Callable[[], object]:
    """A new client per review, each with the same script."""
    return lambda: FakeClaude(*replies).client


async def review_and_grade(
    folder: Path,
    settings: Settings,
    cases: list[Case],
    reviewer: Callable,
    judge: Callable,
    *,
    repeats: int = 1,
    budget: float = 100,
) -> tuple[list[ReviewScore], str]:
    async with await start_run(folder, settings, cases, repeats) as run:
        await review_all(run, settings, cases, reviewer, Budget(budget), parallel=2)
        by_id = {case.id: case for case in cases}
        await grade_all(run, by_id, judge, Budget(budget), model=MODEL)
        return await scored(run, cases)


async def scored(run: Run, cases: list[Case]) -> tuple[list[ReviewScore], str]:
    grades = load_grades(run)
    by_id = {case.id: case for case in cases}
    scores = score_run(run, await run.reviews(), by_id, grades, MODEL)
    return scores, report(run, scores, grades)


CALLER = finding(title="Caller not updated", path="app/views.py", start_line=6, end_line=6)


async def test_perfect_reviewer_scores_full_marks(tmp_path, settings, cases):
    scores, text = await review_and_grade(
        tmp_path / "run", settings, cases[:1], always(answer([CALLER])), always(matches("K1"))
    )
    assert scores[0].caught == {0}
    assert list(scores[0].verdicts.values()) == [Verdict.CAUGHT]
    assert "1 of 1 (100%, likely 21% to 100%)" in text
    assert "Findings that are useful** | 1 of 1 (100%)" in text
    assert "Check these grades" not in text


async def test_silent_reviewer_scores_nothing(tmp_path, settings, cases):
    scores, text = await review_and_grade(
        tmp_path / "run", settings, cases, always(answer([])), always(), repeats=2
    )
    assert [s.problem for s in scores] == [None] * 4
    assert "0 of 2 (0%, likely 0% to 79%)" in text  # two passes are still one bug
    assert "no findings" in text


async def test_failed_review_is_not_a_miss(tmp_path, settings, cases):
    broken = always(reply(stop="refusal", stop_details={"type": "refusal", "category": "cyber"}))
    scores, text = await review_and_grade(tmp_path / "run", settings, cases[:1], broken, always())
    assert "declined" in scores[0].problem
    assert "Reviews scored | 0 of 1" in text
    assert "Known bugs caught** | no data" in text
    assert "## Not scored" in text


async def test_failed_grading_is_not_a_miss(tmp_path, settings, cases):
    reviewer = always(answer([CALLER, CALLER]))
    for judge in (
        always(matches("K1")),  # one answer missing
        always(matches("K1", "K7")),  # not on the list
        always(httpx2.Response(500, json={"error": {"type": "api_error", "message": "x"}})),
    ):
        scores, text = await review_and_grade(
            tmp_path / "run", settings, cases[:1], reviewer, judge
        )
        assert scores[0].problem.startswith("grading failed")
        assert "Known bugs caught** | no data" in text
    # Grading again later repairs it, without paying for the review again.
    scores, _ = await review_and_grade(
        tmp_path / "run", settings, cases[:1], always(), always(matches("K1", "none"))
    )
    assert list(scores[0].verdicts.values()) == [Verdict.CAUGHT, Verdict.UNJUDGED]


async def test_each_kind_of_finding(tmp_path, settings, cases):
    case = cases[0]
    case.real = [Known(summary="SQL injection", source="x")]
    case.false_alarms = [Known(summary="Wrong idea", source="x")]
    titles = ["bug", "bug again", "real", "mistake", "new"]
    claude = FakeClaude(matches("K1", "K1", "K2", "K3", "none"))
    scores, text = await review_and_grade(
        tmp_path / "run",
        settings,
        [case],
        always(answer([{**CALLER, "title": title} for title in titles])),
        lambda: claude.client,
    )
    assert list(scores[0].verdicts.values()) == [
        Verdict.CAUGHT,
        Verdict.DUPLICATE,
        Verdict.REAL,
        Verdict.WRONG,
        Verdict.UNJUDGED,
    ]
    assert "40% to 60%, 1 of 5 not judged" in text
    assert "Wrong or repeated findings per PR | 2.0 to 3.0" in text
    # The judge must not know which items are bugs, or what the labels say about them.
    prompt = claude.requests[0]["messages"][0]["content"][0]["text"]
    assert "K3 (no location)\nWrong idea" in prompt
    assert "false" not in prompt.lower()
    assert "tools" not in claude.requests[0]


async def test_judge_and_line_numbers_disagree(tmp_path, settings, cases):
    elsewhere = finding(title="Elsewhere", path="app/users.py")
    _, text = await review_and_grade(
        tmp_path / "run",
        settings,
        cases[:1],
        always(answer([elsewhere, CALLER])),
        always(matches("K1", "none")),
    )
    assert "“Elsewhere” at app/users.py:1 counts as the known bug, but points somewhere" in text
    assert "“Caller not updated” at app/views.py:6 is next to the known bug, but" in text


async def test_budget_stops_the_run_and_it_can_continue(tmp_path, settings, cases):
    settings.max_cost_usd = 5
    expensive = always(answer([], usage={"output_tokens": 150_000}))  # $3
    folder = tmp_path / "run"
    scores, _ = await review_and_grade(
        folder, settings, cases, expensive, always(), repeats=2, budget=9
    )
    # $3, $6, and then another $5 would not fit.
    assert [s.problem for s in scores] == [None, None, "not reviewed yet", "not reviewed yet"]
    scores, _ = await review_and_grade(
        folder, settings, cases, always(answer([])), always(), repeats=2, budget=9
    )
    assert [s.problem for s in scores] == [None] * 4


async def test_budget_is_held_back_while_reviews_run():
    budget = Budget(10)
    running, most = 0, 0

    async def spend() -> bool:
        nonlocal running, most
        async with budget.hold(5) as fits:
            if not fits:
                return False
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.01)
            running -= 1
            budget.spent += 2
            return True

    results = await asyncio.gather(*(spend() for _ in range(8)))
    assert most == 2
    # After three at $2 there is $4 left, which is not enough for another.
    assert sum(results) == 3
    assert budget.spent == 6


async def test_slow_review_is_stopped(tmp_path, settings, cases):
    async with await start_run(tmp_path / "run", settings, cases[:1], 1) as run:
        await review_all(
            run, settings, cases, always(answer([])), Budget(9), parallel=1, seconds=0.01
        )
        [score], _ = await scored(run, cases)
        assert score.problem == "review failed: Stopped after 0 minutes."


async def test_runs_do_not_mix_versions(tmp_path, settings, cases):
    folder = tmp_path / "run"
    async with await start_run(folder, settings, cases, 1):
        pass
    settings.reviewer_effort = "low"
    with pytest.raises(RunError, match="different effort"):
        await start_run(folder, settings, cases, 1)
    settings.reviewer_effort = "high"
    with pytest.raises(RunError, match="different cases, repeats"):
        await start_run(folder, settings, cases[:1], 2)


async def test_people_label_new_findings(tmp_path, settings, cases):
    found = [CALLER, finding(title="Injection"), finding(title="Nonsense"), finding(title="Again")]
    reviewer, judge = always(answer(found)), always(matches("K1", "none", "none", "none"))
    folder, case = tmp_path / "run", cases[0]
    await review_and_grade(folder, settings, [case], reviewer, judge)

    async with await start_run(folder, settings, [case], 1) as run:
        scores, _ = await scored(run, [case])
        assert await show_known_verdicts(run, scores) == 3
        statuses = [f.status for f in (await run.reviews())[1].findings]
        assert statuses == ["approved", "pending", "pending", "pending"]
        assert learn(case, (await run.reviews())[1], "Run 1") == 0  # nobody decided anything yet

        for finding_id, change in {
            2: FindingUpdate(status="approved"),
            3: FindingUpdate(status="rejected", reject_reason="false_positive", note="No."),
            4: FindingUpdate(status="rejected", reject_reason="duplicate"),
        }.items():
            async with run.sessions() as session:
                await services.decide(session, finding_id, change)
        scores, text = await scored(run, [case])
        assert "Findings that are useful** | 2 of 4 (50%)" in text
        review = (await run.reviews())[1]
        assert learn(case, review, "Run 1") == 2
        assert learn(case, review, "Run 1") == 0
        assert [k.source for k in case.real] == ["Run 1, finding 2"]
        assert [k.source for k in case.false_alarms] == ["Run 1, finding 3: false_positive, No."]
        # New labels make the old grades out of date.
        scores, _ = await scored(run, [case])
        assert scores[0].problem == "not graded yet"


async def test_judging_a_run_does_not_change_its_later_reviews(tmp_path, settings, cases):
    claude = FakeClaude(answer([CALLER]), answer([CALLER]))
    async with await start_run(tmp_path / "run", settings, cases[:1], 2) as run:
        one_review = Budget(settings.max_cost_usd)
        await review_all(run, settings, cases, lambda: claude.client, one_review, parallel=1)
        async with run.sessions() as session:
            change = FindingUpdate(status="rejected", reject_reason="intended")
            await services.decide(session, 1, change)
        assert len(claude.requests) == 1
        await review_all(run, settings, cases, lambda: claude.client, Budget(100), parallel=1)
    assert len(claude.requests) == 2
    assert "settled_findings" not in str(claude.requests)


async def test_labelling_cannot_spend_or_post(tmp_path, settings, cases):
    """The findings are about other people's PRs, so posting them must be impossible."""
    folder = tmp_path / "run"
    async with await start_run(folder, settings, cases, 1):
        pass
    app = create_app(settings.model_copy(update={"data_dir": folder}), labelling="first")
    headers = {"authorization": f"Bearer {PASSWORD}"}
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app), base_url="http://localhost"
        ) as client,
    ):
        for path in ("/api/reviews", "/api/reviews/1/publish"):
            body = {"pr_url": "https://github.com/octo/app/pull/7"}
            assert (await client.post(path, json=body, headers=headers)).status_code == 403
        await client.post("/login", data={"password": PASSWORD})
        page = (await client.get("/")).text
        assert "Evaluation run" in page
        assert 'name="pr_url"' not in page
        assert 'name="pr_url"' not in (await client.get("/reviews/1")).text
        assert (await client.get("/reviews/1/publish")).status_code == 403
        for path in ("/reviews", "/reviews/1/publish"):
            assert (await client.post(path)).status_code == 403
        await asyncio.sleep(0.05)
        rows = (await client.get("/api/reviews", headers=headers)).json()
        assert {row["status"] for row in rows} == {"queued"}  # no worker picked them up


async def test_team_report(tmp_path, settings, cases):
    """The report shows what each agent contributes, and when the checker threw out a known bug."""
    settings.review_mode = "team"
    near_the_bug = finding(title="Wrong call", path="app/views.py", start_line=5, end_line=5)

    def team() -> object:
        return FakeTeam(
            security=[answer([finding(title="New")])],
            cross_file=[answer([near_the_bug])],
            verifier=[rulings((1, "real"), (2, "not_real"))],
        ).client

    scores, text = await review_and_grade(
        tmp_path / "run", settings, cases[:1], team, always(matches("none"))
    )
    assert scores[0].caught == set()
    assert "a team of reviewers with a checker" in text
    assert "| Security reviewer | 0 | 0 | 0 | 1 | $0.00 |" in text
    assert "| Checker |  |  |  |  | $0.00 |" in text
    assert "ruled out 1 findings as not real and 0 as duplicates" in text
    assert "the checker ruled out “Wrong call” next to it, at app/views.py:5. Checked 2." in text


async def test_compare_runs(tmp_path, settings, cases):
    async def run_one(name: str, reviewer: Callable, judge: Callable) -> Run:
        await review_and_grade(tmp_path / name, settings, cases[:1], reviewer, judge)
        async with await start_run(tmp_path / name, settings, cases[:1], 1) as run:
            scores = (await scored(run, cases))[0]
        return run, scores

    nothing = await run_one("first", always(answer()), always())
    broken = await run_one("broken", always(reply(stop="refusal")), always())
    unsure = await run_one("unsure", always(answer([finding()])), always(matches("none")))
    settings.review_mode = "team"

    def team() -> object:
        return FakeTeam(cross_file=[answer([CALLER])], verifier=[rulings((1, "real"))]).client

    found = await run_one("second", team, always(matches("K1")))

    text = compare(*nothing, *found)
    assert "What differs: review_mode (single → team)." in text
    assert "| **Known bugs caught** | 0 of 1 (0%" in text
    assert "| 0 of 1 | 1 of 1 |" in text
    # One more bug is not enough to rule out luck.
    assert "**second is not shown to be better, so first stays.**" in text
    assert "at least this well on known bugs 50% of the time" in text
    # A failed review is no score, and findings nobody judged are no verdict.
    text = compare(*broken, *found)
    assert "one side has no score: app-7" in text
    assert "better" not in text
    assert "**No verdict yet: 1 new findings of unsure" in compare(*unsure, *found)


@pytest.mark.parametrize(
    ("values", "chance", "better"),
    [
        ([0, 0, 0], 1, False),
        ([1, 1, 1, 1], 1 / 16, False),
        ([1, 1, 1, 1, 1, 0], 1 / 32, True),
        ([1, 1, 1, 1, 1, -1], 7 / 64, False),
        ([-1, -1, -1, -1, -1], 1, False),
        # With several passes a PR can differ by a part of a bug.
        ([Fraction(1, 3)] * 5, 1 / 32, True),
    ],
)
def test_only_a_clear_difference_counts(values, chance: float, better: bool):
    difference = Difference({str(n): Fraction(value) for n, value in enumerate(values)})
    assert difference.chance == pytest.approx(chance)
    assert difference.is_better is better


def test_case_files(tmp_path, cases):
    save_case(cases[0], tmp_path)
    save_case(cases[1], tmp_path, private=True)
    assert (tmp_path / "private/app-9.json").exists()
    loaded = load_cases(tmp_path)
    assert loaded == {case.id: case for case in cases}
    loaded["app-9"].confirmed = True
    save_case(loaded["app-9"], tmp_path)  # stays in the private folder
    assert load_cases(tmp_path)["app-9"].confirmed
    (tmp_path / "other.json").write_text(cases[0].model_dump_json())
    with pytest.raises(ValueError, match="unique id"):
        load_cases(tmp_path)


def test_wilson_interval():
    low, high = wilson(0.5, 16)
    assert (round(low, 2), round(high, 2)) == (0.28, 0.72)
    assert wilson(0, 10)[0] == 0
    assert wilson(1, 10)[1] == 1


def test_our_cases_are_complete():
    """Anything that would make a score misleading should fail here first."""
    cases = list(load_cases().values())
    if not cases:
        pytest.skip("no cases yet")
    assert len({(c.owner, c.repo, c.number) for c in cases}) == len(cases)
    for case in cases:
        assert case.bugs or case.why, case.id
        for bug in case.bugs:
            assert bug.locations, case.id
            assert bug.source.startswith("https://github.com/"), case.id
            # The agent sees the title and description, so they must not give the answer away.
            fix = bug.source.rstrip("/").split("/")[-1].split()[0]
            assert f"#{fix}" not in case.body, case.id
    committed = [c for c in cases if not (Path("evals/cases/private") / f"{c.id}.json").exists()]
    assert Path("evals/CASES.md").read_text() == describe(committed)
