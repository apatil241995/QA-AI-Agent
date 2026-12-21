import pytest

from app.github.client import GitHubError, PullRequestRef
from tests.fakes import FakeGitHub

REF = PullRequestRef("octo", "app", 7)


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/octo/app/pull/7",
        " https://github.com/octo/app/pull/7/ ",
        "https://github.com/octo/app/pull/7/files",
        "https://github.com/octo/app/pull/7/files?w=1#diff-1",
        "https://github.com/octo/app/pull/7#issuecomment-1",
    ],
)
def test_pr_urls(url: str):
    assert PullRequestRef.from_url(url) == REF


@pytest.mark.parametrize(
    "url",
    [
        "",
        "octo/app#7",
        "http://github.com/octo/app/pull/7",
        "https://github.com.evil.example/octo/app/pull/7",
        "https://github.com/octo/app/issues/7",
        "https://github.com/octo/../pull/7",
        "https://github.com/octo/app/pull/7x",
    ],
)
def test_other_urls_are_refused(url: str):
    with pytest.raises(ValueError, match="Expected a URL"):
        PullRequestRef.from_url(url)


async def test_pull_request_uses_the_merge_base():
    github = FakeGitHub(head="a" * 40, base="b" * 40, merge_base="c" * 40)
    pull = await github.client.get_pull_request(REF)
    assert (pull.head_sha, pull.merge_base_sha) == ("a" * 40, "c" * 40)
    assert github.requests[0].headers["authorization"].endswith("gh-token")


@pytest.mark.parametrize(
    ("status", "expected"), [(401, "rejected the token"), (404, "not found"), (422, "(422)")]
)
async def test_errors_are_explained(status: int, expected: str):
    github = FakeGitHub(head="a" * 40, base="b" * 40)
    github.status = status
    with pytest.raises(GitHubError) as error:
        await github.client.get_pull_request(REF)
    assert expected in str(error.value)


async def test_unexpected_commit_ids_never_reach_git():
    github = FakeGitHub(head="--upload-pack=evil", base="b" * 40)
    with pytest.raises(GitHubError, match="unexpected commit"):
        await github.client.get_pull_request(REF)
