from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.worker import Worker


async def _session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessions() as session:
        yield session


def _worker(request: Request) -> Worker:
    return request.app.state.worker


SessionDep = Annotated[AsyncSession, Depends(_session)]
WorkerDep = Annotated[Worker, Depends(_worker)]
