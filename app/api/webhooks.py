"""Where GitHub reports what happens to pull requests.

This is the only address that answers to the outside world, so it trusts nothing before it has
checked the signature. It only puts a review in the queue: GitHub waits ten seconds at most.
"""

import hashlib
import hmac
import logging

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import Receive, Scope, Send

from app import automatic
from app.api.deps import NotWhileLabelling, SessionDep, SettingsDep
from app.github.client import PullRequestRef

logger = logging.getLogger("uvicorn.error")

PATH = "/webhooks/github"
# A pull request event is mostly the PR's description, which GitHub limits to 65,536 characters.
_MAX_BYTES = 5_000_000
# Each of these can mean that there is code to review that was not there before.
_ACTIONS = {"opened", "reopened", "ready_for_review", "synchronize"}
# They open many pull requests at once, which would use up the daily limit on version numbers.
_DEPENDENCY_BOTS = {"dependabot[bot]", "renovate[bot]"}

router = APIRouter(tags=["webhooks"])


class OnlyWebhooksFromOutside(TrustedHostMiddleware):
    """Requests from GitHub arrive under a public host name. Nothing else may be reached by it."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] == PATH:
            await self.app(scope, receive, send)
        else:
            await super().__call__(scope, receive, send)


class _Head(BaseModel):
    sha: str


class _User(BaseModel):
    login: str


class _Pull(BaseModel):
    html_url: str
    title: str
    # Missing if the account was deleted.
    user: _User | None = None
    draft: bool = False
    head: _Head


class _Event(BaseModel):
    action: str
    pull_request: _Pull


@router.post(PATH, dependencies=[NotWhileLabelling])
async def github_event(
    request: Request, response: Response, session: SessionDep, settings: SettingsDep
) -> dict[str, str]:
    """For GitHub only. The answer says what was done, and GitHub shows it next to the event."""
    if settings.github_webhook_secret is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "GITHUB_WEBHOOK_SECRET is not set.")
    body = await _read(request)
    secret = settings.github_webhook_secret.get_secret_value()
    if not _is_signed(body, secret, request.headers.get("x-hub-signature-256", "")):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "The signature is wrong. The webhook secret on GitHub and GITHUB_WEBHOOK_SECRET have "
            "to be the same.",
        )

    kind = request.headers.get("x-github-event")
    if kind == "ping":
        return {"result": "connected"}
    if kind != "pull_request":
        return _ignored(f"{kind} events are not used.")
    try:
        event = _Event.model_validate_json(body)
        ref = PullRequestRef.from_url(event.pull_request.html_url)
    except (ValidationError, ValueError) as error:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "This is not a pull request event of github.com in JSON. Set the webhook's content "
            "type to application/json.",
        ) from error

    pull = event.pull_request
    if event.action not in _ACTIONS:
        return _ignored(f"'{event.action}' does not need a review.")
    if f"{ref.owner}/{ref.repo}".lower() not in settings.auto_review_repos:
        return _ignored("The repository is not in AUTO_REVIEW_REPOS.")
    if pull.draft:
        return _ignored("The pull request is a draft.")
    if pull.user and pull.user.login in _DEPENDENCY_BOTS:
        return _ignored("Dependency updates are not reviewed automatically.")
    review = await automatic.queue_review(
        session, settings, ref, title=pull.title, head_sha=pull.head.sha
    )
    if review is None:
        return _ignored("This commit has a review already.")
    logger.info("Review %s is queued for %s", review.id, review.pr_url)
    response.status_code = status.HTTP_202_ACCEPTED
    return {"result": "queued", "review": str(review.id)}


def _ignored(reason: str) -> dict[str, str]:
    return {"result": "ignored", "reason": reason}


async def _read(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > _MAX_BYTES:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "The event is too large.")
    return bytes(body)


def _is_signed(body: bytes, secret: str, signature: str) -> bool:
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected.encode(), signature.encode())
