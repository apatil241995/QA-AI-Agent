import shutil

import pytest

from app.config import Settings
from app.context.builder import ReviewContext
from app.context.static_analysis import _OXLINT
from tests.conftest import PY_BASE, PY_HEAD, TS_BASE, TS_HEAD, BuildContext

needs_oxlint = pytest.mark.skipif(not shutil.which(_OXLINT), reason="run `npm install` first")


def symbol(context: ReviewContext, name: str):
    return next(item for item in context.symbols if item.symbol.qualified_name == name)


async def test_python_pr(make_context: BuildContext):
    context = await make_context(PY_BASE, PY_HEAD)
    assert context.languages == ["python"]
    assert context.linter_failures == {}

    changed = symbol(context, "find_user")
    assert "signature changed" in changed.change
    # The caller is in a file the PR does not touch.
    assert ("app/views.py", 6) in [(r.path, r.line) for r in changed.references]

    removed = symbol(context, "old_helper")
    assert removed.change == "removed"
    assert ("app/views.py", 5) in [(r.path, r.line) for r in removed.references]

    assert ("bandit", "B608", 2) in [(h.tool, h.rule, h.line) for h in context.hints]


@needs_oxlint
async def test_typescript_pr(make_context: BuildContext):
    context = await make_context(TS_BASE, TS_HEAD)
    assert context.languages == ["typescript"]
    assert context.linter_failures == {}

    changed = symbol(context, "loadUser")
    # Reached through a tsconfig alias, an index file and a local rename.
    assert ("web/src/Page.tsx", 4) in [(r.path, r.line) for r in changed.references]

    rules = {(hint.tool, hint.rule) for hint in context.hints}
    assert ("semgrep", "html-from-variable") in rules
    assert any(tool == "oxlint" and "exhaustive-deps" in rule for tool, rule in rules)


@needs_oxlint
async def test_the_pr_cannot_switch_off_linters(make_context: BuildContext):
    head = {
        **TS_HEAD,
        **PY_HEAD,
        "app/users.py": PY_HEAD["app/users.py"].replace('")\n', '")  # nosec  # noqa\n'),
        ".semgrepignore": "**\n",
        ".oxlintrc.json": '{"ignorePatterns": ["**"]}',
        "pyproject.toml": '[tool.ruff]\nexclude = ["**"]\n[tool.bandit]\nskips = ["B608"]\n',
        ".bandit": "[bandit]\nskips: B608\n",
    }
    context = await make_context({**TS_BASE, **PY_BASE}, head)
    assert context.linter_failures == {}
    assert {"bandit", "semgrep", "oxlint"} <= {hint.tool for hint in context.hints}


async def test_rendered_context(make_context: BuildContext):
    context = await make_context(PY_BASE, PY_HEAD)
    text = context.render()
    assert text.startswith(f'<pull_request id="{context.boundary}">')
    assert "     1 +def find_user(db, user_id, tenant):" in text
    assert "app/views.py:6: return find_user(db, user_id) [imported from the definition]" in text


async def test_skipped_files_are_listed(make_context: BuildContext, settings: Settings):
    settings.max_file_diff_lines = 50
    context = await make_context(
        {"a.py": "x = 1\n"},
        {
            "a.py": "x = 2\n",
            "big.py": "y = 1\n" * 100,
            "package-lock.json": "{}\n",
            "node_modules/x/index.js": "1\n",
            "logo.png": b"\0\1",
        },
    )
    assert [file.path for file in context.files] == ["a.py"]
    assert {file.path: file.incomplete for file in context.skipped} == {
        "big.py": True,
        "package-lock.json": False,
        "node_modules/x/index.js": False,
        "logo.png": False,
    }
    assert len(context.incomplete_reasons) == 1
    assert "big.py" in context.render()


async def test_index_limit_is_reported(make_context: BuildContext, settings: Settings):
    settings.max_indexed_files = 2
    context = await make_context(PY_BASE, PY_HEAD)
    assert context.index.file("app/users.py") is not None  # changed files always fit
    assert "1 source files were not indexed" in context.incomplete_reasons[0]
