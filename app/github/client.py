import re
from dataclasses import dataclass

import httpx2
from githubkit import GitHub
from githubkit.exception import GitHubException, RateLimitExceeded, RequestFailed

_PR_URL = re.compile(
    r"https://github\.com/(?P<owner>[A-Za-z0-9-]+)/(?P<repo>[A-Za-z0-9._-]+)/pull/(?P<number>\d{1,9})"
    r"(?:/[a-z]*)?/?(?:[?#].*)?"
)
_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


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


class GitHubClient:
    def __init__(
        self, token: str | None, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self.token = token
        self._github = GitHub(token, user_agent="qa-ai-agent", async_transport=transport)

    async def get_pull_request(self, ref: PullRequestRef) -> PullRequest:
        try:
            response = await self._github.rest.pulls.async_get(ref.owner, ref.repo, ref.number)
            pull = response.json()
            base_sha, head_sha = pull["base"]["sha"], pull["head"]["sha"]
            # The PR diff is taken from the merge base, not from the tip of the base branch.
            comparison = await self._github.rest.repos.async_compare_commits(
                ref.owner, ref.repo, f"{base_sha}...{head_sha}", per_page=1
            )
            merge_base_sha = comparison.json()["merge_base_commit"]["sha"]
        except RateLimitExceeded as error:
            raise GitHubError("GitHub's rate limit was reached. Try again later.") from error
        except RequestFailed as error:
            raise GitHubError(_explain(error.response.status_code, ref)) from error
        except GitHubException as error:
            raise GitHubError("Could not reach GitHub.") from error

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
        )


def _explain(status: int, ref: PullRequestRef) -> str:
    name = f"{ref.owner}/{ref.repo}#{ref.number}"
    if status == 401:
        return "GitHub rejected the token. Check GITHUB_TOKEN in .env."
    if status in {403, 404}:
        return (
            f"{name} was not found, or the token cannot read it. Private repositories need a token "
            "with Contents: read and Pull requests: read."
        )
    return f"GitHub returned an error ({status}) for {name}."
