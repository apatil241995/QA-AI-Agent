"""Stores agent runs while they happen, so that cost and progress survive a crash."""

from collections.abc import Awaitable, Callable

from pydantic import BaseModel
from sqlalchemy import func, select

from app.agents.loop import AgentResult, OnTurn
from app.db import SessionFactory
from app.models import AgentRun, utcnow


class RunRecorder:
    def __init__(self, sessions: SessionFactory, review_id: int, model: str) -> None:
        self._sessions = sessions
        self._review_id = review_id
        self._model = model

    async def spent(self) -> float:
        """What this review has cost so far, including attempts that were cut off."""
        async with self._sessions() as session:
            total = select(func.coalesce(func.sum(AgentRun.cost_usd), 0.0))
            return await session.scalar(total.where(AgentRun.review_id == self._review_id)) or 0.0

    async def record[T: BaseModel](
        self, role: str, run: Callable[[OnTurn[T]], Awaitable[AgentResult[T]]]
    ) -> tuple[int, AgentResult[T]]:
        """Runs an agent and returns the id of its database row with its result."""
        async with self._sessions.begin() as session:
            row = AgentRun(review_id=self._review_id, role=role, model=self._model)
            session.add(row)
            await session.flush()
            run_id = row.id

        async def save_progress(result: AgentResult[T]) -> None:
            await self._save(run_id, result)

        result = await run(save_progress)
        await self._save(run_id, result, final=True)
        return run_id, result

    async def _save[T: BaseModel](
        self, run_id: int, result: AgentResult[T], *, final: bool = False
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
