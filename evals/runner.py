"""Review every case with the real agent and keep the results.

Each run has its own folder and database, so it never mixes with your own reviews. Pull requests
come from the case files: every run sees the same text and commits, and nothing can be posted.
"""

import asyncio
import contextlib
import hashlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel
from sqlalchemy import func, select, update
from sqlalchemy.orm import selectinload

from app.agents.orchestrator import Orchestrator
from app.config import PROJECT_ROOT, Settings
from app.db import SessionFactory, create_engine, create_session_factory, migrate
from app.github.client import PullRequest, PullRequestRef
from app.llm import ModelClient
from app.models import AgentRun, Finding, Review, utcnow
from app.schemas import ReviewStatus, RunStatus
from app.worker import Worker
from evals.cases import Case

REVIEW_SECONDS = 45 * 60


class RunItem(BaseModel):
    case_id: str
    repeat: int
    review_id: int


class RunInfo(BaseModel):
    name: str
    created_at: str
    config: dict[str, str | int | float | None]
    items: list[RunItem]


class RunError(Exception):
    """A problem with a message for the person at the terminal."""


@dataclass
class Run:
    folder: Path
    info: RunInfo
    sessions: SessionFactory

    async def reviews(self) -> dict[int, Review]:
        async with self.sessions() as session:
            rows = await session.scalars(
                select(Review).options(
                    selectinload(Review.findings).selectinload(Finding.decisions),
                    selectinload(Review.agent_runs),
                )
            )
            return {review.id: review for review in rows}


class PinnedPulls:
    """Serves pull requests from the case files instead of from GitHub."""

    def __init__(self, cases: list[Case], token: str | None) -> None:
        self._token = token
        self._pulls = {case.ref: case.to_pull() for case in cases}

    async def get_pull_request(self, ref: PullRequestRef) -> PullRequest:
        return self._pulls[ref]

    async def clone_token(self, ref: PullRequestRef) -> str | None:
        return self._token


class Budget:
    """Holds back the most a task may cost before it starts, so the total stays under the limit."""

    def __init__(self, limit_usd: float) -> None:
        self.limit = limit_usd
        self.spent = 0.0
        self._held = 0.0
        self._changed = asyncio.Condition()

    @contextlib.asynccontextmanager
    async def hold(self, amount: float) -> AsyncIterator[bool]:
        """Yields False if the amount does not fit, even after everything running has finished."""
        async with self._changed:
            await self._changed.wait_for(lambda: self._fits(amount) or self._held == 0)
            fits = self._fits(amount)
            if fits:
                self._held += amount
        try:
            yield fits
        finally:
            if fits:
                async with self._changed:
                    self._held -= amount
                    if self._held < 1e-9:
                        self._held = 0.0
                    self._changed.notify_all()

    def _fits(self, amount: float) -> bool:
        return self.spent + self._held + amount <= self.limit + 1e-9


def run_config(settings: Settings) -> dict[str, str | int | float | None]:
    """What must stay the same for the results of one run to belong together."""
    return {
        "provider": settings.llm_provider,
        "model": settings.model,
        "review_mode": settings.review_mode,
        "effort": settings.reviewer_effort,
        "verifier_effort": settings.verifier_effort,
        "max_cost_usd": settings.max_cost_usd,
        "max_turns": settings.max_turns,
        "max_output_tokens": settings.max_output_tokens,
        "max_diff_lines": settings.max_diff_lines,
        "max_file_diff_lines": settings.max_file_diff_lines,
        "max_indexed_files": settings.max_indexed_files,
        "code": _code_version(),
    }


def _code_version() -> str:
    """Changes whenever the code or prompts that shape a review change."""
    app = PROJECT_ROOT / "app"
    files = [
        *app.glob("agents/*.py"),
        *app.glob("llm/*.py"),
        *app.glob("context/**/*"),
        app / "github/diff.py",
    ]
    digest = hashlib.sha256()
    for path in sorted([*files, app / "schemas.py"]):
        if path.is_file() and path.suffix != ".pyc":
            digest.update(path.relative_to(app).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:12]


@contextlib.asynccontextmanager
async def open_run(
    folder: Path, *, create: RunInfo | None = None, cases: list[Case] | None = None
) -> AsyncIterator[Run]:
    info_file = folder / "run.json"
    if create is None and not info_file.exists():
        raise RunError(f"There is no run called {folder.name}.")
    engine = create_engine(f"sqlite+aiosqlite:///{folder / 'reviews.db'}")
    try:
        await migrate(engine)
        sessions = create_session_factory(engine)
        if create is not None:
            create.items = await _queue(sessions, cases or [], create.config["repeats"])
            info_file.write_text(create.model_dump_json(indent=2) + "\n")
        info = RunInfo.model_validate_json(info_file.read_text())
        yield Run(folder, info, sessions)
    finally:
        await engine.dispose()


async def start_run(
    folder: Path, settings: Settings, cases: list[Case], repeats: int
) -> contextlib.AbstractAsyncContextManager[Run]:
    """Create the run, or continue it if it exists and nothing that affects it has changed."""
    config = {**run_config(settings), "repeats": repeats}
    if (folder / "run.json").exists():
        info = RunInfo.model_validate_json((folder / "run.json").read_text())
        changed = [name for name, value in config.items() if info.config.get(name) != value]
        if {item.case_id for item in info.items} != {case.id for case in cases}:
            changed.append("cases")
        if changed:
            raise RunError(
                f"Run {folder.name} was started with a different {', '.join(sorted(changed))}. "
                "Use a new name, so that different versions are not mixed."
            )
        return open_run(folder)
    info = RunInfo(name=folder.name, created_at=utcnow().isoformat(), config=config, items=[])
    return open_run(folder, create=info, cases=cases)


async def _queue(sessions: SessionFactory, cases: list[Case], repeats: int) -> list[RunItem]:
    items = []
    async with sessions.begin() as session:
        # One full pass after another, so a run that stops early still covers every case evenly.
        for repeat in range(1, repeats + 1):
            for case in cases:
                review = Review(owner=case.owner, repo=case.repo, pr_number=case.number)
                session.add(review)
                await session.flush()
                items.append(RunItem(case_id=case.id, repeat=repeat, review_id=review.id))
    return items


async def review_all(
    run: Run,
    settings: Settings,
    cases: list[Case],
    connect: Callable[[], ModelClient],
    budget: Budget,
    *,
    parallel: int,
    retry_failed: bool = False,
    on_done: Callable[[Review], None] = lambda review: None,
    seconds: float = REVIEW_SECONDS,
) -> None:
    """Run the queued reviews. Stops early when the next one might not fit in the budget."""
    settings = settings.model_copy(update={"data_dir": run.folder, "database_url": None})
    token = settings.github_token.get_secret_value() if settings.github_token else None
    orchestrator = Orchestrator(
        settings, run.sessions, PinnedPulls(cases, token), connect, recall_decisions=False
    )
    queue = Worker(run.sessions, orchestrator)
    await queue.recover()
    if retry_failed:
        async with run.sessions.begin() as session:
            await session.execute(
                update(Review)
                .where(Review.status == ReviewStatus.FAILED)
                .values(status=ReviewStatus.QUEUED, attempts=0, error=None, finished_at=None)
            )

    async def work() -> None:
        while True:
            async with budget.hold(settings.max_cost_usd) as fits:
                review_id = await queue.claim() if fits else None
                if review_id is None:
                    return
                before = await _cost(run.sessions, review_id)
                try:
                    async with asyncio.timeout(seconds):
                        await orchestrator.run(review_id)
                except TimeoutError:
                    await _time_out(run.sessions, review_id, seconds)
                finally:
                    budget.spent += await _cost(run.sessions, review_id) - before
            on_done((await run.reviews())[review_id])

    async with asyncio.TaskGroup() as group:
        for _ in range(parallel):
            group.create_task(work())


async def _cost(sessions: SessionFactory, review_id: int) -> float:
    async with sessions() as session:
        total = select(func.coalesce(func.sum(AgentRun.cost_usd), 0.0))
        return await session.scalar(total.where(AgentRun.review_id == review_id)) or 0.0


async def _time_out(sessions: SessionFactory, review_id: int, seconds: float) -> None:
    async with sessions.begin() as session:
        await session.execute(
            update(AgentRun)
            .where(AgentRun.review_id == review_id, AgentRun.status == RunStatus.RUNNING)
            .values(status=RunStatus.INTERRUPTED, finished_at=utcnow())
        )
        await session.execute(
            update(Review)
            .where(Review.id == review_id)
            .values(
                status=ReviewStatus.FAILED,
                stage=None,
                error=f"Stopped after {seconds / 60:.0f} minutes.",
                finished_at=utcnow(),
            )
        )
