import pytest

from app.context.workspace import WorkspaceError, _credentials
from tests.conftest import OpenWorkspace
from tests.fakes import GitRepo


@pytest.mark.parametrize("path", ["../secret", "/etc/passwd", "a/../../x", "", "a\0b"])
async def test_paths_outside_the_checkout_are_refused(
    path: str, repo: GitRepo, open_workspace: OpenWorkspace
):
    sha = repo.commit({"a.txt": "hi\n"})
    workspace = await open_workspace(sha, sha)
    with pytest.raises(WorkspaceError):
        workspace.read_head(path)
    with pytest.raises(WorkspaceError):
        await workspace.read_base(path)


async def test_symlinks_are_never_followed(repo: GitRepo, open_workspace: OpenWorkspace):
    (repo.path / "link").symlink_to("/etc/passwd")
    sha = repo.commit({"a.txt": "hi\n"})
    workspace = await open_workspace(sha, sha)
    # Checked out as a plain file that holds the target's name.
    assert workspace.read_head("link") == "/etc/passwd"
    # Even a real link, however it got there, cannot be read through.
    (workspace.head_dir / "real").symlink_to("/etc/passwd")
    with pytest.raises(WorkspaceError):
        workspace.read_head("real")


async def test_base_version_and_search(repo: GitRepo, open_workspace: OpenWorkspace):
    base = repo.commit({"src/a.py": "old = 1\n", "b.txt": "old\n"})
    head = repo.commit({"src/a.py": "new = 1\nnewer = 2\n"})
    workspace = await open_workspace(base, head)
    assert await workspace.read_base("src/a.py") == "old = 1\n"
    assert await workspace.search(r"\bnew\b", None) == ["src/a.py:1:new = 1"]
    assert await workspace.search("old", "src/**") == []
    assert await workspace.search("--open-files-in-pager=touch x", None) == []
    with pytest.raises(WorkspaceError, match="Search failed"):
        await workspace.search("(", None)
    with pytest.raises(WorkspaceError, match="relative"):
        await workspace.search("x", "../*")


async def test_token_is_not_written_to_disk(repo: GitRepo, open_workspace: OpenWorkspace):
    sha = repo.commit({"a.txt": "hi\n"})
    workspace = await open_workspace(sha, sha)
    env = _credentials("secret-token")
    secret = env["GIT_CONFIG_VALUE_0"].split()[-1]
    await workspace._git("fetch", "--depth=1", str(repo.path), sha, env=env)
    for file in workspace.root.rglob("*"):
        if file.is_file():
            data = file.read_bytes()
            assert b"secret-token" not in data
            assert secret.encode() not in data
