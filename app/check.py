"""`python -m app.check`: is everything ready for automatic reviews? Free, and changes nothing."""

import asyncio
import sys
from collections.abc import AsyncIterator

from pydantic import ValidationError

from app.api.webhooks import PATH
from app.config import Settings, get_settings
from app.github.app import EVENT, PERMISSIONS, GitHubApp
from app.github.client import GitHubError, PullRequestRef

_STRENGTH = ["read", "write", "admin"]


async def check(settings: Settings, app: GitHubApp | None) -> AsyncIterator[tuple[bool, str]]:
    """Yields (is it fine, what was checked)."""
    if settings.github_webhook_secret is None:
        yield False, "GITHUB_WEBHOOK_SECRET is not set, so no event is accepted."
    if not settings.auto_review_repos:
        yield False, "AUTO_REVIEW_REPOS is empty, so nothing is reviewed automatically."
    if settings.auto_review_daily_cost_usd < settings.max_cost_usd:
        yield False, "AUTO_REVIEW_DAILY_COST_USD is below MAX_COST_USD, so no review can start."
    if app is None:
        yield False, "GITHUB_APP_ID and GITHUB_APP_PRIVATE_KEY_PATH are not set."
        return

    details = await app.details()
    yield True, f"Signed in as the GitHub App {details['name']} ({details['html_url']})"
    for name, needed in PERMISSIONS.items():
        granted = details["permissions"].get(name)
        fine = granted is not None and _STRENGTH.index(granted) >= _STRENGTH.index(needed)
        yield fine, f"Permission {name}: needs {needed}, has {granted or 'none'}"
    yield EVENT in details["events"], f"Subscribed to {EVENT} events"
    url = await app.webhook_url()
    yield bool(url and url.endswith(PATH)), f"Webhook URL ends with {PATH}: {url or 'not set'}"
    for name in sorted(settings.auto_review_repos):
        owner, repo = name.split("/")
        yield await app.is_installed(PullRequestRef(owner, repo, 0)), f"Installed on {name}"

    last = await app.last_delivery()
    if last is None:
        yield False, "GitHub has not sent any event yet."
    else:
        answer = last["status_code"]
        hint = " The webhook secrets differ." if answer == 401 else ""
        yield (
            200 <= answer < 300,
            f"Last event from GitHub: {last['event']} at {last['delivered_at']}, answer: "
            f"{last['status']} ({answer}).{hint}",
        )


async def _main() -> int:
    problems = 0
    try:
        settings = get_settings()
        async for fine, text in check(settings, GitHubApp.from_settings(settings)):
            print(f"{'ok     ' if fine else 'PROBLEM'}  {text}")
            problems += not fine
    except ValidationError as error:
        # Not the error itself: it can contain the values of secrets.
        for problem in error.errors():
            print(f"PROBLEM  .env: {'.'.join(map(str, problem['loc']))} {problem['msg']}")
        return 1
    except GitHubError as error:
        print(f"PROBLEM  {error}")
        return 1
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
