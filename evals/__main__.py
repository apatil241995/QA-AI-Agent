"""Measure how good the reviews are. See `python -m evals --help` and the README."""

import argparse
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

import anthropic
import uvicorn
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.agents.loop import NO_CREDENTIALS
from app.agents.orchestrator import connect_claude
from app.config import Settings, get_settings
from app.context.builder import ReviewContext, build_context
from app.context.workspace import Workspace, WorkspaceError
from app.db import create_engine, create_session_factory, migrate
from app.github.client import GitHubClient, GitHubError, PullRequest, PullRequestRef
from app.main import create_app
from app.models import Finding, Review
from evals.cases import CASES_DIR, Case, case_id, describe, load_cases, save_case
from evals.compare import compare
from evals.grade import grade_all, load_grades
from evals.label import learn, show_known_verdicts
from evals.runner import Budget, RunError, open_run, review_all, start_run
from evals.score import report, score_run

_OVERVIEW = CASES_DIR.parent / "CASES.md"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=text, description=text)

    command("cases", "Write evals/CASES.md, an overview of all cases and labels.")
    add = command("add", "Add a pull request as a case. You then fill in its labels.")
    add.add_argument("url")
    check = command("check", "Check out every case and make sure its labels point at real code.")
    check.add_argument("ids", nargs="*")
    confirm = command("confirm", "Mark the labels of cases as checked by you.")
    confirm.add_argument("ids", nargs="*", help="all cases if left out")

    run = command("run", "Review the cases and grade the results. Costs money.")
    run.add_argument("name", help="name of a new run, or of one to continue")
    run.add_argument("--mode", choices=["single", "team"], help="left out: REVIEW_MODE")
    run.add_argument("--only", nargs="+", metavar="ID", help="use only these cases")
    run.add_argument("--repeats", type=int, default=1, help="passes over the cases")
    run.add_argument("--parallel", type=int, default=3)
    run.add_argument("--retry-failed", action="store_true")
    grade = command("grade", "Grade a run again, after labels have changed. Costs a little.")
    grade.add_argument("name")
    for paid in (run, grade):
        paid.add_argument(
            "--budget", type=float, required=True, metavar="USD", help="the most this may cost"
        )
    for name, text in (
        ("report", "Print the scores of a run."),
        ("label", "Open the dashboard on a run, to judge its new findings."),
    ):
        command(name, text).add_argument("name")
    versus = command("compare", "Is the second run better than the first?")
    versus.add_argument("first")
    versus.add_argument("second")
    save = command("save-labels", "Add your decisions from a run to the cases.")
    save.add_argument("name", nargs="?", help="left out: use your own reviews instead of a run")

    args = parser.parse_args()
    settings = get_settings()
    try:
        match args.command:
            case "cases":
                _write_overview()
            case "add":
                asyncio.run(_add(settings, args.url))
            case "check":
                sys.exit(asyncio.run(_check(settings, _pick(args.ids))))
            case "confirm":
                _confirm(_pick(args.ids))
            case "run":
                asyncio.run(_run(settings, args))
            case "grade":
                asyncio.run(_grade(settings, args.name, Budget(args.budget)))
            case "report":
                asyncio.run(_report(settings, args.name))
            case "compare":
                asyncio.run(_compare(settings, args.first, args.second))
            case "label":
                _label(settings, args.name)
            case "save-labels":
                asyncio.run(_save_labels(settings, args.name))
    except (RunError, GitHubError, WorkspaceError, ValueError) as error:
        sys.exit(f"Error: {error}")


def _pick(ids: list[str] | None) -> list[Case]:
    cases = load_cases()
    if unknown := set(ids or []) - set(cases):
        raise RunError(f"There are no cases called {', '.join(sorted(unknown))}.")
    chosen = [case for case in cases.values() if not ids or case.id in ids]
    if not chosen:
        raise RunError("There are no cases yet.")
    return chosen


def _folder(settings: Settings, name: str) -> Path:
    if not name.replace("-", "").replace("_", "").replace(".", "").isalnum() or name[0] == ".":
        raise RunError("A run name can only have letters, digits, dots, dashes and underscores.")
    return settings.data_dir / "evals" / name


def _write_overview() -> None:
    # Private cases stay out, because this file is committed.
    private = {path.stem for path in (CASES_DIR / "private").glob("*.json")}
    _OVERVIEW.write_text(describe([c for c in load_cases().values() if c.id not in private]))
    print(f"Wrote {_OVERVIEW}")


def _confirm(cases: list[Case]) -> None:
    for case in cases:
        case.confirmed = True
        save_case(case)
    _write_overview()
    print(f"Confirmed {len(cases)} cases.")


async def _open(settings: Settings, pull: PullRequest, root: Path) -> ReviewContext:
    workspace = await Workspace.create(
        root,
        clone_url=pull.ref.clone_url,
        head_sha=pull.head_sha,
        merge_base_sha=pull.merge_base_sha,
        token=settings.github_token.get_secret_value() if settings.github_token else None,
        git_timeout=settings.git_timeout_seconds,
    )
    return await build_context(pull, workspace, settings)


async def _add(settings: Settings, url: str) -> None:
    case, private = await _fetch_case(settings, PullRequestRef.from_url(url))
    print(f"Wrote {save_case(case, private=private)}. Fill in its labels, then run check.")


async def _fetch_case(settings: Settings, ref: PullRequestRef) -> tuple[Case, bool]:
    token = settings.github_token.get_secret_value() if settings.github_token else None
    pull = await GitHubClient(token).get_pull_request(ref)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        context = await _open(settings, pull, Path(root))
    python = sum(file.path.endswith((".py", ".pyi")) for file in context.files)
    case = Case(
        id=case_id(ref),
        language="python" if python * 2 >= len(context.files) else "typescript",
        owner=ref.owner,
        repo=ref.repo,
        number=ref.number,
        merged=pull.merged_at,
        base_branch=pull.base_branch,
        head_sha=pull.head_sha,
        merge_base_sha=pull.merge_base_sha,
        title=pull.title,
        body=pull.body,
    )
    return case, pull.private


async def _check(settings: Settings, cases: list[Case]) -> int:
    """Free: everything a review does before the first call to Claude."""
    slots = asyncio.Semaphore(3)

    async def check(case: Case) -> bool:
        async with slots:
            started = time.monotonic()
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
                try:
                    context = await _open(settings, case.to_pull(), Path(root))
                    problems, facts = _inspect(case, context)
                except WorkspaceError as error:
                    problems, facts = [str(error)], ""
            mark = "PROBLEM" if problems else "ok     "
            print(f"{mark} {case.id}: {facts}, {time.monotonic() - started:.0f}s", flush=True)
            for problem in problems:
                print(f"        {problem}")
            return not problems

    results = await asyncio.gather(*(check(case) for case in cases))
    print(f"{sum(results)} of {len(cases)} cases are usable.")
    return 0 if all(results) else 1


def _inspect(case: Case, context: ReviewContext) -> tuple[list[str], str]:
    problems = list(context.incomplete_reasons)
    problems += [f"{name} did not run: {why}" for name, why in context.linter_failures.items()]
    if not context.files:
        problems.append("Every changed file is skipped.")
    for item in [*case.bugs, *case.real, *case.false_alarms]:
        if not item.locations:
            problems.append(f"No location: {item.summary[:60]}")
        for place in item.locations:
            lines = context.workspace.read_head(place.path).count("\n") + 1
            if not place.start_line <= place.end_line <= lines:
                problems.append(f"{place.path} has no lines {place.start_line}-{place.end_line}.")
    changed = sum(file.line_count for file in context.files)
    return problems, (
        f"{case.language}, {len(case.bugs)} known bugs, {len(context.files)} files, "
        f"{changed} diff lines, {len(context.render()) // 1000}k characters of context"
    )


async def _run(settings: Settings, args: argparse.Namespace) -> None:
    cases = _pick(args.only)
    if args.repeats < 1 or args.parallel < 1:
        raise RunError("--repeats and --parallel must be at least 1.")
    if args.budget < settings.max_cost_usd:
        raise RunError(
            f"One review may cost up to ${settings.max_cost_usd:.2f} (MAX_COST_USD), so the budget "
            "has to be at least that."
        )
    if args.mode:
        settings = settings.model_copy(update={"review_mode": args.mode})
    await _preflight(settings)
    budget = Budget(args.budget)
    done = 0

    def show(review: Review) -> None:
        nonlocal done
        done += 1
        outcome = review.error or f"{len(review.findings)} findings"
        print(
            f"{done}. {review.owner}/{review.repo}#{review.pr_number}: {review.status}, {outcome}, "
            f"${review.cost_usd:.2f} (total ${budget.spent:.2f})",
            flush=True,
        )

    async with await start_run(_folder(settings, args.name), settings, cases, args.repeats) as run:
        await review_all(
            run,
            settings,
            cases,
            lambda: connect_claude(settings),
            budget,
            parallel=args.parallel,
            retry_failed=args.retry_failed,
            on_done=show,
        )
    await _grade(settings, args.name, budget)


async def _preflight(settings: Settings) -> None:
    """A free call, so that a missing sign-in does not turn into a run full of failures."""
    try:
        async with connect_claude(settings) as claude:
            await claude.models.retrieve(settings.model)
    except (anthropic.CredentialsError, anthropic.AuthenticationError, TypeError) as error:
        raise RunError(NO_CREDENTIALS) from error
    except anthropic.AnthropicError as error:
        raise RunError(f"The Claude API is not usable: {error}") from error


async def _grade(settings: Settings, name: str, budget: Budget) -> None:
    async with open_run(_folder(settings, name)) as run:
        await grade_all(
            run, load_cases(), lambda: connect_claude(settings), budget, model=settings.model
        )
    await _report(settings, name)


async def _report(settings: Settings, name: str) -> None:
    async with open_run(_folder(settings, name)) as run:
        grades = load_grades(run)
        scores = score_run(run, await run.reviews(), load_cases(), grades, settings.model)
        text = report(run, scores, grades)
        (run.folder / "report.md").write_text(text)
        print(f"{text}\nSaved as {run.folder / 'report.md'}")


async def _compare(settings: Settings, first: str, second: str) -> None:
    cases = load_cases()
    async with (
        open_run(_folder(settings, first)) as one,
        open_run(_folder(settings, second)) as two,
    ):
        scores = [
            score_run(run, await run.reviews(), cases, load_grades(run), settings.model)
            for run in (one, two)
        ]
        text = compare(one, scores[0], two, scores[1])
        target = two.folder / f"compared-with-{first}.md"
    target.write_text(text + "\n")
    print(f"{text}\n\nSaved as {target}")


def _label(settings: Settings, name: str) -> None:
    folder = _folder(settings, name)

    async def prepare() -> int:
        async with open_run(folder) as run:
            scores = score_run(
                run, await run.reviews(), load_cases(), load_grades(run), settings.model
            )
            return await show_known_verdicts(run, scores)

    print(f"{asyncio.run(prepare())} new findings to judge at http://localhost:8001")
    print(f"When you are done: python -m evals save-labels {name}")
    isolated = settings.model_copy(
        update={
            "data_dir": folder,
            "database_url": None,
            "github_token": None,
            "github_app_id": None,
            "github_webhook_secret": None,
        }
    )
    uvicorn.run(create_app(isolated, labelling=name), port=8001, log_level="warning")


async def _save_labels(settings: Settings, name: str | None) -> None:
    cases = load_cases()
    if name is None:
        await _learn_from_dashboard(settings, cases)
        return
    added = 0
    async with open_run(_folder(settings, name)) as run:
        reviews = await run.reviews()
        for item in run.info.items:
            if case := cases.get(item.case_id):
                new = learn(case, reviews[item.review_id], f"Judged in run {name}")
                if new:
                    save_case(case)
                added += new
    print(f"Added {added} labels. Grade the run again to use them.")


async def _learn_from_dashboard(settings: Settings, cases: dict[str, Case]) -> None:
    """Your own reviews become cases too: what you approved and rejected are the labels."""
    engine = create_engine(settings.resolved_database_url)
    try:
        await migrate(engine)
        async with create_session_factory(engine)() as session:
            rows = await session.scalars(
                select(Review)
                .where(Review.findings.any(Finding.decisions.any()))
                .options(selectinload(Review.findings).selectinload(Finding.decisions))
            )
            reviews = list(rows)
    finally:
        await engine.dispose()
    for review in reviews:
        ref = PullRequestRef(review.owner, review.repo, review.pr_number)
        case, private = cases.get(case_id(ref)), False
        if case is None:
            case, private = await _fetch_case(settings, ref)
        if case.head_sha != review.head_sha:
            print(f"Skipped {case.url}: it has changed since the review.")
            continue
        if added := learn(case, review, f"Judged in review {review.id}"):
            cases[case.id] = case
            print(f"{added} labels added to {save_case(case, private=private)}")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent.parent)
    main()
