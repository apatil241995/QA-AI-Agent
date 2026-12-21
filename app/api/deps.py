from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.github.publisher import Publisher
from app.worker import Worker


async def _session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessions() as session:
        yield session


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _worker(request: Request) -> Worker:
    return request.app.state.worker


def _publisher(request: Request) -> Publisher:
    return request.app.state.publisher


SessionDep = Annotated[AsyncSession, Depends(_session)]
SettingsDep = Annotated[Settings, Depends(_settings)]
WorkerDep = Annotated[Worker, Depends(_worker)]
PublisherDep = Annotated[Publisher, Depends(_publisher)]


def _not_while_labelling(request: Request) -> None:
    if request.app.state.labelling:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "This is an evaluation run. Reviews cannot be started or posted from here.",
        )


# For every route that can spend money or post to GitHub.
NotWhileLabelling = Depends(_not_while_labelling)
