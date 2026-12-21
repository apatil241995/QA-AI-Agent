"""Run one review from start to finish and store the result."""

import logging
import tempfile
from collections.abc import Callable
from pathlib import Path

from anthropic import AsyncAnthropic, CredentialsError
from sqlalchemy import func, select

from app.agents.loop import NO_CREDENTIALS, AgentResult, Limits
from app.agents.reviewer import CheckedFindings, check_findings, run_reviewer
from app.config import Settings
from app.context.builder import ReviewContext, build_context
from app.context.workspace import Workspace, WorkspaceError
from app.db import SessionFactory
from app.github.client import GitHubError, PullRequestRef, PullSource
from app.models import AgentRun, Finding, Review, utcnow
from app.schemas import ReviewOutput, ReviewStatus, RunStatus

logger = logging.getLogger(__name__)


def connect_claude(settings: Settings) -> AsyncAnthropic:
    """Raises CredentialsError if a sign-in exists but cannot be used."""
    key = settings.anthropic_api_key
    # A review is many calls in a row, so a short overload should not throw it away.
    return AsyncAnthropic(api_key=key.get_secret_value() if key else None, max_retries=5)


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        sessions: SessionFactory,
        github: PullSource,
        connect_claude: Callable[[], AsyncAnthropic],
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._github = github
        self._connect_claude = connect_claude

    async def run(self, review_id: int) -> None:
        try:
            # Connect first: without credentials there is no point in fetching anything.
            async with self._connect_claude() as claude:
                await self._run(review_id, claude)
        except CredentialsError:
            await self._fail(review_id, NO_CREDENTIALS)
        except (GitHubError, WorkspaceError) as error:
            await self._fail(review_id, str(error))
        except Exception:
            logger.exception("Review %s failed", review_id)
            await self._fail(review_id, "Internal error. The server log has the details.")

    async def _run(self, review_id: int, claude: AsyncAnthropic) -> None:
        settings = self._settings
        async with self._sessions() as session:
            review = await session.get_one(Review, review_id)
            ref = PullRequestRef(review.owner, review.repo, review.pr_number)

        await self._update(review_id, stage="Fetching the pull request")
        pull = await self._github.get_pull_request(ref)
        await self._update(
            review_id,
            title=pull.title,
            head_sha=pull.head_sha,
            merge_base_sha=pull.merge_base_sha,
            stage="Checking out the code",
        )

        folder = settings.data_dir / "workspaces"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f"review-{review_id}-", dir=folder, ignore_cleanup_errors=True
        ) as root:
            workspace = await Workspace.create(
                Path(root),
                clone_url=ref.clone_url,
                head_sha=pull.head_sha,
                merge_base_sha=pull.merge_base_sha,
                token=self._github.token,
                git_timeout=settings.git_timeout_seconds,
            )
            await self._update(review_id, stage="Reading the repository")
            context = await build_context(pull, workspace, settings)
            if not context.files:
                await self._finish_without_review(review_id, context)
                return
            await self._update(review_id, stage="Reviewing")
            run_id, result = await self._review(review_id, context, claude)
            checked = check_findings(context, result.output) if result.output else CheckedFindings()
            await self._store(review_id, run_id, context, result, checked)

    async def _review(
        self, review_id: int, context: ReviewContext, claude: AsyncAnthropic
    ) -> tuple[int, AgentResult[ReviewOutput]]:
        settings = self._settings
        async with self._sessions.begin() as session:
            # Earlier attempts count too, so restarts cannot spend past the limit.
            spent = await session.scalar(
                select(func.coalesce(func.sum(AgentRun.cost_usd), 0.0)).where(
                    AgentRun.review_id == review_id
                )
            )
            run = AgentRun(review_id=review_id, role="reviewer", model=settings.model)
            session.add(run)
            await session.flush()
            run_id = run.id

        async def save_progress(result: AgentResult[ReviewOutput]) -> None:
            await self._save_run(run_id, result)

        remaining = settings.max_cost_usd - (spent or 0.0)
        if remaining <= 0:
            result = AgentResult[ReviewOutput](
                status=RunStatus.FAILED,
                error="Earlier attempts already used the cost limit for this review.",
                model=settings.model,
            )
        else:
            result = await run_reviewer(
                claude,
                context,
                model=settings.model,
                effort=settings.reviewer_effort,
                limits=Limits(
                    max_turns=settings.max_turns,
                    max_cost_usd=remaining,
                    max_output_tokens=settings.max_output_tokens,
                ),
                on_turn=save_progress,
            )
        await self._save_run(run_id, result, final=True)
        return run_id, result

    async def _save_run(
        self, run_id: int, result: AgentResult[ReviewOutput], *, final: bool = False
    ) -> None:
        usage = result.usage
        async with self._sessions.begin() as session:
            run = await session.get_one(AgentRun, run_id)
            run.model = result.model
            run.turns = result.turns
            run.stop_reason = result.stop_reason
            run.input_tokens = usage.input_tokens
            run.output_tokens = usage.output_tokens
            run.cache_read_tokens = usage.cache_read_tokens
            run.cache_write_tokens = usage.cache_write_tokens
            run.cost_usd = usage.cost_usd
            if final:
                run.status = result.status
                run.error = result.error
                run.trace = result.messages
                run.finished_at = utcnow()

    async def _store(
        self,
        review_id: int,
        run_id: int,
        context: ReviewContext,
        result: AgentResult[ReviewOutput],
        checked: CheckedFindings,
    ) -> None:
        incomplete = list(context.incomplete_reasons)
        if result.status is RunStatus.LIMITED and result.error:
            incomplete.append(result.error)
        if result.output is None:
            status = ReviewStatus.FAILED
        else:
            status = ReviewStatus.PARTIAL if incomplete else ReviewStatus.COMPLETED
        async with self._sessions.begin() as session:
            for finding in checked.kept:
                session.add(
                    Finding(
                        review_id=review_id,
                        agent_run_id=run_id,
                        in_diff=finding.in_diff,
                        snippet=finding.snippet,
                        **finding.draft.model_dump(mode="json"),
                    )
                )
            review = await session.get_one(Review, review_id)
            review.status = status
            review.stage = None
            review.error = result.error if result.output is None else None
            review.summary = result.output.summary if result.output else None
            review.coverage = _coverage(context, incomplete, checked.dropped)
            review.finished_at = utcnow()

    async def _finish_without_review(self, review_id: int, context: ReviewContext) -> None:
        incomplete = context.incomplete_reasons
        await self._update(
            review_id,
            status=ReviewStatus.PARTIAL if incomplete else ReviewStatus.COMPLETED,
            stage=None,
            summary="No reviewable files: every changed file was skipped.",
            coverage=_coverage(context, incomplete, []),
            finished_at=utcnow(),
        )

    async def _fail(self, review_id: int, reason: str) -> None:
        await self._update(
            review_id,
            status=ReviewStatus.FAILED,
            stage=None,
            error=reason,
            finished_at=utcnow(),
        )

    async def _update(self, review_id: int, **values: object) -> None:
        async with self._sessions.begin() as session:
            review = await session.get_one(Review, review_id)
            for name, value in values.items():
                setattr(review, name, value)


def _coverage(context: ReviewContext, incomplete: list[str], dropped: list[str]) -> dict:
    return {
        "languages": context.languages,
        "reviewed_files": [file.path for file in context.files],
        "skipped_files": [{"path": f.path, "reason": f.reason} for f in context.skipped],
        "incomplete": incomplete,
        "linter_failures": context.linter_failures,
        "dropped_findings": dropped,
    }
