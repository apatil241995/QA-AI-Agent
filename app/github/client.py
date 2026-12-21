import contextlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx2
from githubkit import GitHub
from githubkit.exception import GitHubException, RateLimitExceeded, RequestFailed

_PR_URL = re.compile(
    r"https://github\.com/(?P<owner>[A-Za-z0-9-]+)/(?P<repo>[A-Za-z0-9._-]+)/pull/(?P<number>\d{1,9})"
    r"(?:/[a-z]*)?/?(?:[?#].*)?"
)
_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


USER_AGENT = "qa-ai-agent"
RATE_LIMITED = "GitHub's rate limit was reached. Try again later."

# What each job needs. A GitHub App gets a token with exactly these permissions.
_CLONE = {"contents": "read"}
_READ = {"contents": "read", "pull_requests": "read"}
_POST = {"pull_requests": "write"}


class GitHubError(Exception):
    """A GitHub problem with a message that is safe and useful to show the user."""


@dataclass(frozen=True, slots=True)
class PullRequestRef:
    owner: str
    repo: str
    number: int

    @classmethod
    def from_url(cls, url: str) -> "PullRequestRef":
        match = _PR_URL.fullmatch(url.strip())
        if match is None or match["repo"] in {".", ".."}:
            raise ValueError("Expected a URL like https://github.com/owner/repo/pull/123")
        return cls(match["owner"], match["repo"], int(match["number"]))

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.repo}.git"


@dataclass(frozen=True, slots=True)
class PullRequest:
    ref: PullRequestRef
    title: str
    body: str
    author: str
    base_branch: str
    head_sha: str
    merge_base_sha: str
    private: bool = False
    merged_at: str | None = None
    is_open: bool = True
    is_draft: bool = False
    # Anyone who can read a repository can fork it. A branch in the repository itself was made by
    # someone who may write to it.
    from_fork: bool = False


class PullSource(Protocol):
    """Where a review gets its pull request from."""

    async def get_pull_request(self, ref: PullRequestRef) -> PullRequest: ...

    async def clone_token(self, ref: PullRequestRef) -> str | None: ...


class AppTokens(Protocol):
    async def token_for(self, ref: PullRequestRef, permissions: dict[str, str]) -> str | None:
        """None if the App is not installed on this repository."""


class PostUnconfirmed(GitHubError):
    """A write was sent, but the reply was lost, so it may or may not have happened."""


class PostRejected(GitHubError):
    """GitHub refused the content of a review. Nothing was posted."""


class GitHubClient:
    """Uses the GitHub App where it is installed, and the personal token everywhere else."""

    def __init__(
        self,
        token: str | None,
        *,
        app: AppTokens | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._personal_token = token
        self._app = app
        self._transport = transport

    async def clone_token(self, ref: PullRequestRef) -> str | None:
        return await self._token(ref, _CLONE)

    async def get_pull_request(self, ref: PullRequestRef) -> PullRequest:
        github = await self._connect(ref, _READ)
        with _readable_errors(ref):
            pull = await _get_pull(github, ref)
            base_sha, head_sha = pull["base"]["sha"], pull["head"]["sha"]
            # The PR diff is taken from the merge base, not from the tip of the base branch.
            comparison = await github.rest.repos.async_compare_commits(
                ref.owner, ref.repo, f"{base_sha}...{head_sha}", per_page=1
            )
            merge_base_sha = comparison.json()["merge_base_commit"]["sha"]

        for sha in (head_sha, merge_base_sha):
            if not _SHA.fullmatch(sha):
                raise GitHubError("GitHub returned an unexpected commit id.")
        return PullRequest(
            ref=ref,
            title=pull["title"],
            body=pull["body"] or "",
            author=(pull["user"] or {}).get("login", "ghost"),
            base_branch=pull["base"]["ref"],
            head_sha=head_sha,
            merge_base_sha=merge_base_sha,
            private=bool(pull["base"]["repo"]["private"]),
            merged_at=pull["merged_at"],
            is_open=pull["state"] == "open",
            is_draft=bool(pull.get("draft")),
            # The head repository is missing if the fork was deleted.
            from_fork=(pull["head"]["repo"] or {}).get("id") != pull["base"]["repo"]["id"],
        )

    async def get_head_sha(self, ref: PullRequestRef) -> str:
        github = await self._connect(ref, _READ)
        with _readable_errors(ref):
            return (await _get_pull(github, ref))["head"]["sha"]

    async def find_review(self, ref: PullRequestRef, marker: str) -> str | None:
        """The URL of the review whose text contains `marker`."""
        github = await self._connect(ref, _READ)
        page = 1
        while True:
            with _readable_errors(ref):
                response = await github.rest.pulls.async_list_reviews(
                    ref.owner, ref.repo, ref.number, per_page=100, page=page
                )
            reviews = response.json()
            for review in reviews:
                if marker in (review["body"] or ""):
                    return review["html_url"]
            if len(reviews) < 100:
                return None
            page += 1

    async def create_review(
        self, ref: PullRequestRef, *, commit: str, body: str, comments: list[dict[str, Any]]
    ) -> str:
        """Post a review that neither approves nor blocks the PR. Returns its URL."""
        # By default the library repeats a request after a server error. For a write that could
        # post the same review several times.
        github = await self._connect(ref, _POST, auto_retry=False)
        try:
            response = await github.arequest(
                "POST",
                f"/repos/{ref.owner}/{ref.repo}/pulls/{ref.number}/reviews",
                json={
                    "commit_id": commit,
                    "event": "COMMENT",
                    "body": body,
                    "comments": comments,
                },
            )
        except RateLimitExceeded as error:
            raise GitHubError(RATE_LIMITED) from error
        except RequestFailed as error:
            status = error.response.status_code
            if status >= 500:
                raise PostUnconfirmed(f"GitHub had a server error ({status}).") from error
            if status == 422:
                raise PostRejected("GitHub did not accept the review's content.") from error
            if status in {401, 403, 404}:
                raise GitHubError(
                    "GitHub did not allow posting. The GitHub App or GITHUB_TOKEN needs Pull "
                    "requests: read and write for this repository."
                ) from error
            raise GitHubError(_explain(status, ref)) from error
        except GitHubException as error:
            raise PostUnconfirmed("The connection to GitHub was lost while posting.") from error
        return response.json()["html_url"]

    async def _token(self, ref: PullRequestRef, permissions: dict[str, str]) -> str | None:
        token = await self._app.token_for(ref, permissions) if self._app else None
        return token or self._personal_token

    async def _connect(
        self, ref: PullRequestRef, permissions: dict[str, str], *, auto_retry: bool = True
    ) -> GitHub:
        return GitHub(
            await self._token(ref, permissions),
            user_agent=USER_AGENT,
            async_transport=self._transport,
            auto_retry=auto_retry,
            # Before posting, the PR has to be looked up as it is now.
            http_cache=False,
        )


async def _get_pull(github: GitHub, ref: PullRequestRef) -> dict[str, Any]:
    return (await github.rest.pulls.async_get(ref.owner, ref.repo, ref.number)).json()


@contextlib.contextmanager
def _readable_errors(ref: PullRequestRef) -> Iterator[None]:
    try:
        yield
    except RateLimitExceeded as error:
        raise GitHubError(RATE_LIMITED) from error
    except RequestFailed as error:
        raise GitHubError(_explain(error.response.status_code, ref)) from error
    except GitHubException as error:
        raise GitHubError("Could not reach GitHub.") from error


def _explain(status: int, ref: PullRequestRef) -> str:
    name = f"{ref.owner}/{ref.repo}#{ref.number}"
    if status == 401:
        return "GitHub rejected the token. Check GITHUB_TOKEN in .env."
    if status in {403, 404}:
        return (
            f"{name} was not found, or this server cannot read it. Private repositories need the "
            "GitHub App, or a token with Contents: read and Pull requests: read."
        )
    return f"GitHub returned an error ({status}) for {name}."
