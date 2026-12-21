"""Run one review from start to finish and store the result."""

import logging
import tempfile
from collections.abc import Callable
from pathlib import Path

from anthropic import AsyncAnthropic, CredentialsError
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.agents.loop import NO_CREDENTIALS
from app.agents.recorder import RunRecorder
from app.agents.team import Job, Outcome, review_alone, review_as_team
from app.automatic import reason_to_hold, same_pull
from app.config import Settings
from app.context.builder import ReviewContext, SettledFinding, build_context
from app.context.workspace import Workspace, WorkspaceError
from app.db import SessionFactory
from app.github.client import GitHubError, PullRequestRef, PullSource
from app.models import Finding, Review, utcnow
from app.schemas import FindingStatus, ReviewStatus

logger = logging.getLogger(__name__)

_MAX_SETTLED = 50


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
        *,
        recall_decisions: bool = True,
    ) -> None:
        """`recall_decisions`: tell the agents what people decided in earlier reviews of a PR. An
        evaluation turns this off, because there each review has to stand on its own."""
        self._settings = settings
        self._sessions = sessions
        self._github = github
        self._connect_claude = connect_claude
        self._recall_decisions = recall_decisions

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
        if review.automatic:
            async with self._sessions() as session:
                reason = await reason_to_hold(session, settings, review, pull)
            if reason is not None:
                await self._end(review_id, ReviewStatus.HELD, reason)
                return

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
                token=await self._github.clone_token(ref),
                git_timeout=settings.git_timeout_seconds,
            )
            await self._update(review_id, stage="Reading the repository")
            context = await build_context(pull, workspace, settings)
            if not context.files:
                await self._finish_without_review(review_id, context)
                return
            if self._recall_decisions:
                context.settled = await self._settled_findings(ref)
            outcome = await self._review(review_id, context, claude)
            await self._store(review_id, context, outcome)

    async def _review(
        self, review_id: int, context: ReviewContext, claude: AsyncAnthropic
    ) -> Outcome:
        settings = self._settings
        recorder = RunRecorder(self._sessions, review_id, settings.model)
        # Earlier attempts count too, so restarts cannot spend past the limit.
        budget = settings.max_cost_usd - await recorder.spent()
        if budget <= 0:
            return Outcome(error="Earlier attempts already used the cost limit for this review.")

        async def show(stage: str) -> None:
            await self._update(review_id, stage=stage)

        job = Job(claude, context, settings, recorder, budget, on_stage=show)
        return await (review_as_team(job) if settings.review_mode == "team" else review_alone(job))

    async def _settled_findings(self, ref: PullRequestRef) -> list[SettledFinding]:
        """What was posted or rejected in earlier reviews of this PR, newest first."""
        settled = [FindingStatus.PUBLISHED, FindingStatus.REJECTED]
        async with self._sessions() as session:
            findings = await session.scalars(
                select(Finding)
                .join(Review)
                .where(same_pull(ref), Finding.status.in_(settled))
                .options(selectinload(Finding.decisions))
                .order_by(Finding.id.desc())
                .limit(_MAX_SETTLED)
            )
            return [_settled(finding) for finding in findings]

    async def _store(self, review_id: int, context: ReviewContext, outcome: Outcome) -> None:
        incomplete = [*context.incomplete_reasons, *outcome.incomplete]
        if outcome.error is not None:
            status = ReviewStatus.FAILED
        else:
            status = ReviewStatus.PARTIAL if incomplete else ReviewStatus.COMPLETED
        async with self._sessions.begin() as session:
            for finding in outcome.findings:
                session.add(
                    Finding(
                        review_id=review_id,
                        agent_run_id=finding.run_id,
                        in_diff=finding.in_diff,
                        snippet=finding.snippet,
                        verification=finding.verification,
                        **finding.draft.model_dump(mode="json"),
                    )
                )
            review = await session.get_one(Review, review_id)
            review.status = status
            review.stage = None
            review.error = outcome.error
            review.summary = outcome.summary
            review.coverage = _coverage(context, incomplete, outcome)
            review.finished_at = utcnow()

    async def _finish_without_review(self, review_id: int, context: ReviewContext) -> None:
        incomplete = context.incomplete_reasons
        await self._update(
            review_id,
            status=ReviewStatus.PARTIAL if incomplete else ReviewStatus.COMPLETED,
            stage=None,
            summary="No reviewable files: every changed file was skipped.",
            coverage=_coverage(context, incomplete, Outcome()),
            finished_at=utcnow(),
        )

    async def _fail(self, review_id: int, reason: str) -> None:
        await self._end(review_id, ReviewStatus.FAILED, reason)

    async def _end(self, review_id: int, status: ReviewStatus, reason: str) -> None:
        await self._update(review_id, status=status, stage=None, error=reason, finished_at=utcnow())

    async def _update(self, review_id: int, **values: object) -> None:
        async with self._sessions.begin() as session:
            review = await session.get_one(Review, review_id)
            for name, value in values.items():
                setattr(review, name, value)


def _settled(finding: Finding) -> SettledFinding:
    last = finding.decisions[-1] if finding.decisions else None
    return SettledFinding(
        title=finding.title,
        path=finding.path,
        line=finding.start_line,
        reject_reason=last.reject_reason if last else None,
        note=last.note if last else None,
        posted=finding.status == FindingStatus.PUBLISHED,
    )


def _coverage(context: ReviewContext, incomplete: list[str], outcome: Outcome) -> dict:
    return {
        "languages": context.languages,
        "reviewed_files": [file.path for file in context.files],
        "skipped_files": [{"path": f.path, "reason": f.reason} for f in context.skipped],
        "incomplete": incomplete,
        "linter_failures": context.linter_failures,
        "dropped_findings": outcome.dropped,
        "not_repeated": len(context.settled),
        "ruled_out": [
            {
                "title": item.finding.draft.title,
                "path": item.finding.draft.path,
                "start_line": item.finding.draft.start_line,
                "agent_run_id": item.finding.run_id,
                "reason": item.reason,
                "duplicate_of": item.kept.draft.title if item.kept else None,
            }
            for item in outcome.ruled_out
        ],
    }
