import asyncio
import contextlib
import logging
import secrets
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.agents.orchestrator import Orchestrator
from app.api import findings, reviews, webhooks
from app.api.deps import SessionDep
from app.auth import Auth, LoginRequired
from app.config import Settings, get_settings
from app.db import create_engine, create_session_factory, migrate
from app.github.app import GitHubApp, keep_redelivering
from app.github.client import GitHubClient
from app.github.publisher import Publisher
from app.llm import ModelClient, connect, describe, has_price
from app.services import NotFoundError
from app.web import routes as web
from app.web.security import SecurityHeaders
from app.worker import Worker

# Uvicorn shows this logger's messages in the terminal.
logger = logging.getLogger("uvicorn.error")


def create_app(
    settings: Settings | None = None,
    *,
    github: GitHubClient | None = None,
    llm: ModelClient | None = None,
    labelling: str | None = None,
) -> FastAPI:
    """`llm` replaces the model set in the settings. With `labelling` set to the name of an
    evaluation run, findings can be judged and nothing else: no review starts and nothing can be
    posted."""
    settings = settings or get_settings()
    generated = None if settings.app_password else secrets.token_urlsafe(16)
    password = generated or settings.app_password.get_secret_value()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        token = settings.github_token.get_secret_value() if settings.github_token else None
        github_app = GitHubApp.from_settings(settings)
        engine = create_engine(settings.resolved_database_url)
        await migrate(engine)
        sessions = create_session_factory(engine)
        github_client = github or GitHubClient(token, app=github_app)
        publisher = Publisher(sessions, github_client)
        await publisher.recover()
        orchestrator = Orchestrator(
            settings, sessions, github_client, lambda: llm or connect(settings)
        )
        worker = Worker(sessions, orchestrator)
        app.state.sessions = sessions
        app.state.worker = worker
        app.state.publisher = publisher
        app.state.has_github_app = github_app is not None
        if generated:
            logger.warning("APP_PASSWORD is not set. Password for this run: %s", generated)
        logger.info("Reviews use %s", describe(settings))
        if not has_price(settings):
            logger.warning(
                "No price is known for %s, so costs are estimated high and reviews stop early. "
                "Set LLM_INPUT_PRICE and LLM_OUTPUT_PRICE.",
                settings.model,
            )
        tasks = []
        if not labelling:
            tasks.append(asyncio.create_task(worker.run_forever()))
            if github_app and settings.auto_review_repos:
                tasks.append(asyncio.create_task(keep_redelivering(github_app)))
        try:
            yield
        finally:
            for task in tasks:
                # A review in progress is picked up again at the next start.
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await engine.dispose()

    app = FastAPI(title="PR review agent", lifespan=lifespan)
    # Stops other websites from reaching this local server through DNS rebinding.
    app.add_middleware(webhooks.OnlyWebhooksFromOutside, allowed_hosts=settings.allowed_hosts)
    app.add_middleware(SecurityHeaders)
    app.state.auth = Auth(password)
    app.state.labelling = labelling
    app.state.settings = settings
    app.include_router(reviews.router)
    app.include_router(findings.router)
    app.include_router(webhooks.router)
    app.include_router(web.router)
    static = Path(web.__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.exception_handler(LoginRequired)
    async def to_login(_request: Request, _error: LoginRequired) -> Response:
        return RedirectResponse("/login", 303)

    @app.exception_handler(NotFoundError)
    async def not_found(request: Request, error: NotFoundError) -> Response:
        if request.method != "GET":
            return JSONResponse({"detail": str(error)}, 404)
        return web.templates.TemplateResponse(
            request, "error.html", {"message": str(error)}, status_code=404
        )

    @app.get("/healthz", tags=["health"])
    async def health(session: SessionDep) -> dict[str, str]:
        await session.execute(text("SELECT 1"))
        return {"status": "ok"}

    return app


app = create_app()
