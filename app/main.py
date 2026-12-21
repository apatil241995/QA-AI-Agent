import asyncio
import contextlib
from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic
from fastapi import FastAPI
from sqlalchemy import text
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.agents.orchestrator import Orchestrator
from app.api import reviews
from app.api.deps import SessionDep
from app.config import Settings, get_settings
from app.db import create_engine, create_session_factory, migrate
from app.github.client import GitHubClient
from app.worker import Worker


def create_app(
    settings: Settings | None = None,
    *,
    github: GitHubClient | None = None,
    anthropic: AsyncAnthropic | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        token = settings.github_token.get_secret_value() if settings.github_token else None
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None

        def connect_claude() -> AsyncAnthropic:
            return anthropic or (AsyncAnthropic(api_key=key) if key else AsyncAnthropic())

        engine = create_engine(settings.resolved_database_url)
        await migrate(engine)
        sessions = create_session_factory(engine)
        orchestrator = Orchestrator(
            settings, sessions, github or GitHubClient(token), connect_claude
        )
        worker = Worker(sessions, orchestrator)
        app.state.sessions = sessions
        app.state.worker = worker
        task = asyncio.create_task(worker.run_forever())
        try:
            yield
        finally:
            # A review in progress is picked up again at the next start.
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await engine.dispose()

    app = FastAPI(title="PR review agent", lifespan=lifespan)
    # Stops other websites from reaching this local server through DNS rebinding.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.include_router(reviews.router)

    @app.get("/healthz", tags=["health"])
    async def health(session: SessionDep) -> dict[str, str]:
        await session.execute(text("SELECT 1"))
        return {"status": "ok"}

    return app


app = create_app()
