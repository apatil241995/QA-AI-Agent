"""A throwaway checkout of one pull request.

Everything in it was written by the PR author and is untrusted. Nothing from the checkout is
ever executed, and reads cannot leave the checkout folder.
"""

import asyncio
import base64
import shutil
from pathlib import Path, PurePosixPath

from app.context.process import CommandTimeout, run
from app.github.diff import FileDiff, parse_diff

_MAX_READ_BYTES = 2_000_000
_MAX_MATCHES_PER_FILE = 50


class WorkspaceError(Exception):
    """A problem with a message that can be shown to the user or handed back to the agent."""


class Workspace:
    def __init__(self, root: Path, head_sha: str, merge_base_sha: str, git_timeout: float) -> None:
        self.root = root.resolve()
        self.head_dir = self.root / "head"
        self.head_sha = head_sha
        self.merge_base_sha = merge_base_sha
        self._git_dir = self.root / "repo.git"
        self._git_timeout = git_timeout

    @classmethod
    async def create(
        cls,
        root: Path,
        *,
        clone_url: str,
        head_sha: str,
        merge_base_sha: str,
        token: str | None,
        git_timeout: float,
    ) -> "Workspace":
        workspace = cls(root, head_sha, merge_base_sha, git_timeout)
        workspace.head_dir.mkdir(parents=True)
        await workspace._git("init", "--quiet", "--bare", str(workspace._git_dir))
        await workspace._git(
            "fetch",
            "--quiet",
            "--depth=1",
            "--no-tags",
            "--no-recurse-submodules",
            clone_url,
            head_sha,
            merge_base_sha,
            env=_credentials(token),
        )
        await workspace._git(
            f"--work-tree={workspace.head_dir}",
            "checkout",
            "--quiet",
            "--force",
            "--detach",
            head_sha,
        )
        return workspace

    async def remove(self) -> None:
        await asyncio.to_thread(shutil.rmtree, self.root, ignore_errors=True)

    async def diff(self) -> list[FileDiff]:
        commits = (self.merge_base_sha, self.head_sha)
        flags = ("--no-ext-diff", "--no-textconv", "--no-color", "--find-renames")
        names, patch = await asyncio.gather(
            self._git("diff", *flags, "--name-status", "-z", *commits),
            self._git("diff", *flags, "--unified=3", *commits),
        )
        return parse_diff(names, patch)

    def resolve(self, path: str) -> Path:
        """Turn a repository path into a real one, refusing anything outside the checkout."""
        relative = PurePosixPath(path)
        if not path or "\0" in path or relative.is_absolute() or ".." in relative.parts:
            raise WorkspaceError(f"'{path}' is not a path inside the repository.")
        full = (self.head_dir / relative).resolve()
        if not full.is_relative_to(self.head_dir):
            raise WorkspaceError(f"'{path}' is not a path inside the repository.")
        return full

    def read_head(self, path: str) -> str:
        full = self.resolve(path)
        if not full.is_file():
            raise WorkspaceError(f"'{path}' does not exist in the PR head.")
        if full.stat().st_size > _MAX_READ_BYTES:
            raise WorkspaceError(f"'{path}' is too large to read.")
        return _decode(path, full.read_bytes())

    async def read_base(self, path: str) -> str:
        self.resolve(path)
        try:
            data = await self._git("cat-file", "blob", f"{self.merge_base_sha}:{path}")
        except WorkspaceError as error:
            raise WorkspaceError(f"'{path}' does not exist in the base version.") from error
        if len(data) > _MAX_READ_BYTES:
            raise WorkspaceError(f"'{path}' is too large to read.")
        return _decode(path, data)

    async def list_files(self) -> list[str]:
        listing = await self._git("ls-tree", "-r", "-z", "--name-only", self.head_sha)
        return [name for name in listing.decode("utf-8", errors="replace").split("\0") if name]

    async def search(self, pattern: str, glob: str | None) -> list[str]:
        """Search the PR head. Returns `path:line:text` strings."""
        if glob and (glob.startswith(("/", ":")) or ".." in PurePosixPath(glob).parts):
            raise WorkspaceError("The glob must be relative to the repository root.")
        code, stdout, stderr = await self._run(
            "grep",
            "-n",
            "-I",
            "-P",
            f"--max-count={_MAX_MATCHES_PER_FILE}",
            "-e",
            pattern,
            self.head_sha,
            "--",
            *([f":(glob){glob}"] if glob else []),
            seconds=30,
        )
        if code == 1:
            return []
        if code != 0:
            reason = stderr.decode("utf-8", errors="replace").strip().removeprefix("fatal: ")
            raise WorkspaceError(f"Search failed: {reason[:300]}")
        prefix = f"{self.head_sha}:"
        lines = stdout.decode("utf-8", errors="replace").removesuffix("\n").split("\n")
        return [line.removeprefix(prefix) for line in lines]

    async def _git(self, *args: str, env: dict[str, str] | None = None) -> bytes:
        code, stdout, stderr = await self._run(*args, env=env, seconds=self._git_timeout)
        if code != 0:
            reason = stderr.decode("utf-8", errors="replace").strip()
            raise WorkspaceError(f"git {args[0]} failed: {reason[-500:]}")
        return stdout

    async def _run(
        self, *args: str, seconds: float, env: dict[str, str] | None = None
    ) -> tuple[int, bytes, bytes]:
        options = {
            "core.hooksPath": "/dev/null",
            "core.symlinks": "false",
            "core.autocrlf": "false",
            "gc.auto": "0",
        }
        try:
            return await run(
                [
                    "git",
                    *(part for key, value in options.items() for part in ("-c", f"{key}={value}")),
                    f"--git-dir={self._git_dir}",
                    *args,
                ],
                cwd=self.root,
                env={
                    "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_CONFIG_GLOBAL": "/dev/null",
                    "GIT_ATTR_NOSYSTEM": "1",
                    "GIT_TERMINAL_PROMPT": "0",
                    "GIT_LFS_SKIP_SMUDGE": "1",
                    **(env or {}),
                },
                seconds=seconds,
            )
        except CommandTimeout as error:
            raise WorkspaceError(str(error)) from error


def _credentials(token: str | None) -> dict[str, str]:
    """Hand git the token through the environment, so it is in neither argv nor any file."""
    if not token:
        return {}
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraHeader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}",
    }


def _decode(path: str, data: bytes) -> str:
    if b"\0" in data[:8_000]:
        raise WorkspaceError(f"'{path}' is a binary file.")
    return data.decode("utf-8", errors="replace")
