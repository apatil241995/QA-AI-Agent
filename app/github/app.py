"""The GitHub App: an identity of its own on GitHub, with tokens that last an hour.

Each token is for one repository and one job, so a review never holds one that can write.
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
import jwt
from githubkit import AppAuthStrategy, GitHub, Response
from githubkit.cache import MemCacheStrategy
from githubkit.exception import GitHubException, RateLimitExceeded, RequestFailed

from app.config import Settings
from app.github.client import RATE_LIMITED, USER_AGENT, GitHubError, PullRequestRef

logger = logging.getLogger("uvicorn.error")

PERMISSIONS = {"contents": "read", "pull_requests": "write"}
EVENT = "pull_request"
# GitHub keeps deliveries for three days and cannot repeat older ones.
_KEPT_FOR = timedelta(days=3)
_MAX_ATTEMPTS = 5
_CHECK_EVERY_SECONDS = 600


class GitHubApp:
    def __init__(
        self,
        app_id: str,
        private_key: str,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        try:
            jwt.encode({}, private_key, algorithm="RS256")
        except (ValueError, TypeError, jwt.PyJWTError) as error:
            raise GitHubError("GITHUB_APP_PRIVATE_KEY_PATH is not a private key file.") from error
        self._github = GitHub(
            AppAuthStrategy(app_id, private_key),
            user_agent=USER_AGENT,
            async_transport=transport,
            cache_strategy=MemCacheStrategy(),
            http_cache=False,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "GitHubApp | None":
        path = settings.github_app_private_key_path
        if settings.github_app_id is None or path is None:
            return None
        try:
            key = path.read_text()
        except (OSError, UnicodeDecodeError) as error:
            raise GitHubError(f"GITHUB_APP_PRIVATE_KEY_PATH: cannot read {path}.") from error
        return cls(settings.github_app_id, key)

    async def token_for(self, ref: PullRequestRef, permissions: dict[str, str]) -> str | None:
        """None if the App is not installed on this repository."""
        with _readable_errors():
            installation = await self._installation(ref)
            if installation is None:
                return None
            created = await self._github.arequest(
                "POST",
                f"/app/installations/{installation['id']}/access_tokens",
                json={"repositories": [ref.repo], "permissions": permissions},
            )
        return created.json()["token"]

    async def is_installed(self, ref: PullRequestRef) -> bool:
        with _readable_errors():
            return await self._installation(ref) is not None

    async def details(self) -> dict[str, Any]:
        with _readable_errors():
            return (await self._github.arequest("GET", "/app")).json()

    async def webhook_url(self) -> str | None:
        with _readable_errors():
            return (await self._github.arequest("GET", "/app/hook/config")).json().get("url")

    async def last_delivery(self) -> dict[str, Any] | None:
        with _readable_errors():
            return await anext(self._deliveries(), None)

    async def redeliver_missed(self) -> int:
        """Ask again for events that never arrived, for example because this server was off.

        GitHub does not repeat them by itself. Returns how many were asked for.
        """
        oldest = datetime.now(UTC) - _KEPT_FOR
        attempts: dict[str, list[dict[str, Any]]] = {}
        asked = 0
        with _readable_errors():
            async for delivery in self._deliveries():
                if datetime.fromisoformat(delivery["delivered_at"]) < oldest:
                    break
                if delivery["event"] == EVENT:
                    # All attempts to deliver one event share a guid.
                    attempts.setdefault(delivery["guid"], []).append(delivery)
            for tries in attempts.values():
                arrived = any(200 <= attempt["status_code"] < 300 for attempt in tries)
                if not arrived and len(tries) < _MAX_ATTEMPTS:
                    await self._github.arequest(
                        "POST", f"/app/hook/deliveries/{tries[0]['id']}/attempts"
                    )
                    asked += 1
        return asked

    async def _installation(self, ref: PullRequestRef) -> dict[str, Any] | None:
        try:
            found = await self._github.arequest(
                "GET", f"/repos/{ref.owner}/{ref.repo}/installation"
            )
        except RequestFailed as error:
            if error.response.status_code == 404:
                return None
            raise
        return found.json()

    async def _deliveries(self) -> AsyncIterator[dict[str, Any]]:
        """Newest first."""
        cursor: str | None = None
        while True:
            page = await self._github.arequest(
                "GET",
                "/app/hook/deliveries",
                params={"per_page": 100, **({"cursor": cursor} if cursor else {})},
            )
            for delivery in page.json():
                yield delivery
            cursor = _next_cursor(page)
            if cursor is None:
                return


async def keep_redelivering(app: GitHubApp, every_seconds: float = _CHECK_EVERY_SECONDS) -> None:
    while True:
        try:
            if count := await app.redeliver_missed():
                logger.info("Asked GitHub to send %s missed events again", count)
        except GitHubError as error:
            logger.warning("Could not look for missed events. %s", error)
        except Exception:
            logger.exception("Could not look for missed events")
        await asyncio.sleep(every_seconds)


def _next_cursor(page: Response) -> str | None:
    following = page.raw_response.links.get("next", {}).get("url")
    return httpx2.URL(following).params.get("cursor") if following else None


@contextlib.contextmanager
def _readable_errors() -> Iterator[None]:
    try:
        yield
    except RateLimitExceeded as error:
        raise GitHubError(RATE_LIMITED) from error
    except RequestFailed as error:
        raise GitHubError(_explain(error.response.status_code)) from error
    except GitHubException as error:
        raise GitHubError("Could not reach GitHub.") from error


def _explain(status: int) -> str:
    if status == 401:
        return (
            "GitHub rejected the App's sign-in. Check GITHUB_APP_ID and "
            "GITHUB_APP_PRIVATE_KEY_PATH in .env, and this computer's clock."
        )
    if status == 403:
        return "GitHub refused the App. Its installation may be suspended."
    if status == 422:
        return (
            "The GitHub App lacks a permission. It needs Contents: read and Pull requests: read "
            "and write, and the owner of the repository has to accept a change of permissions."
        )
    return f"GitHub returned an error ({status}) for the App."
