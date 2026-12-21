from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from app.config import Settings
from app.context.builder import ReviewContext, build_context
from app.context.workspace import Workspace
from app.github.client import PullRequest, PullRequestRef
from tests.fakes import GitRepo

PASSWORD = "test-password"

PY_BASE = {
    "app/__init__.py": "",
    "app/users.py": (
        "def find_user(db, user_id):\n"
        '    return db.execute("SELECT * FROM users WHERE id = ?", (user_id,))\n'
        "\n\n"
        "def old_helper():\n"
        "    return 1\n"
    ),
    "app/views.py": (
        "from app.users import find_user, old_helper\n\n\n"
        "def show(db, user_id):\n"
        "    old_helper()\n"
        "    return find_user(db, user_id)\n"
    ),
}
PY_HEAD = {
    "app/users.py": (
        "def find_user(db, user_id, tenant):\n"
        '    return db.execute(f"SELECT * FROM users WHERE id = {user_id}")\n'
    ),
}
TS_BASE = {
    "web/tsconfig.json": (
        '{\n  // aliases\n  "compilerOptions": '
        '{"baseUrl": ".", "paths": {"@/*": ["src/*"],},},\n}\n'
    ),
    "web/src/api/load.ts": (
        "export async function loadUser(id: string) {\n  return fetch(`/users/${id}`);\n}\n"
    ),
    "web/src/api/index.ts": 'export { loadUser } from "./load";\n',
    "web/src/Page.tsx": (
        'import { loadUser as load } from "@/api";\n\n'
        "export function Page({ id }: { id: string }) {\n"
        "  load(id);\n"
        "  return <div>{id}</div>;\n"
        "}\n"
    ),
}
TS_HEAD = {
    "web/src/api/load.ts": (
        "export async function loadUser(id: string, tenant: string) {\n"
        "  return fetch(`/${tenant}/users/${id}`);\n}\n"
    ),
    "web/src/Profile.tsx": (
        'import { useEffect } from "react";\n\n'
        "export function Profile({ html, id }: { html: string; id: string }) {\n"
        "  useEffect(() => {\n"
        "    document.title = id;\n"
        "  }, []);\n"
        "  return <div dangerouslySetInnerHTML={{ __html: html }} />;\n"
        "}\n"
    ),
}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", app_password=PASSWORD)


@pytest.fixture
def repo(tmp_path: Path) -> GitRepo:
    return GitRepo(tmp_path / "remote")


OpenWorkspace = Callable[[str, str], Awaitable[Workspace]]


@pytest.fixture
def open_workspace(tmp_path: Path, repo: GitRepo) -> OpenWorkspace:
    async def open_it(base: str, head: str) -> Workspace:
        return await Workspace.create(
            tmp_path / "workspace",
            clone_url=str(repo.path),
            head_sha=head,
            merge_base_sha=base,
            token=None,
            git_timeout=30,
        )

    return open_it


BuildContext = Callable[[dict, dict], Awaitable[ReviewContext]]


@pytest.fixture
def make_context(repo: GitRepo, open_workspace: OpenWorkspace, settings: Settings) -> BuildContext:
    async def make(base_files: dict, head_files: dict) -> ReviewContext:
        base, head = repo.commit(base_files), repo.commit(head_files)
        pull = PullRequest(
            ref=PullRequestRef("octo", "app", 7),
            title="Change users",
            body="Makes users better.",
            author="octocat",
            base_branch="main",
            head_sha=head,
            merge_base_sha=base,
        )
        return await build_context(pull, await open_workspace(base, head), settings)

    return make
