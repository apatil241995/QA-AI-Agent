import pytest

from app.context.indexer import Match, RepositoryIndex
from app.context.languages.base import RepoFiles


def build(files: dict[str, str], removed: set[str] = frozenset()) -> RepositoryIndex:
    index = RepositoryIndex(RepoFiles(frozenset(files) | removed, files.get))
    for path, text in files.items():
        if not path.endswith(".json"):
            index.add(path, text)
    return index


def references(index: RepositoryIndex, name: str) -> list[tuple[str, int, Match]]:
    [symbol] = index.find_definitions(name)
    return [(r.path, r.line, r.match) for r in index.find_references(symbol)]


def test_python_imports_aliases_and_reexports():
    index = build(
        {
            "svc/pkg/__init__.py": "from .core import run\n",
            "svc/pkg/core.py": "def run():\n    pass\n\n\ndef again():\n    run()\n",
            "svc/direct.py": "from pkg.core import run as go\n\ngo()\n",
            "svc/through_package.py": "from pkg import run\n\nrun()\n",
            "svc/module.py": "from pkg import core\n\ncore.run()\n",
            "svc/plain.py": "import pkg.core\n\npkg.core.run()\n",
            "svc/unrelated.py": "def f(job):\n    job.run()  # run\n    return 'run'\n",
        }
    )
    assert references(index, "run") == [
        ("svc/direct.py", 1, Match.IMPORTED),
        ("svc/direct.py", 3, Match.IMPORTED),
        ("svc/pkg/__init__.py", 1, Match.IMPORTED),
        ("svc/through_package.py", 1, Match.IMPORTED),
        ("svc/through_package.py", 3, Match.IMPORTED),
        ("svc/pkg/core.py", 6, Match.SAME_FILE),
        ("svc/module.py", 3, Match.VIA_MODULE),
        ("svc/plain.py", 3, Match.VIA_MODULE),
        ("svc/unrelated.py", 2, Match.NAME_ONLY),
    ]


def test_python_relative_imports_and_methods():
    index = build(
        {
            "a/models.py": "class User:\n    @property\n    def name(self):\n        return 1\n",
            "a/b/use.py": "from ..models import User\n\nprint(User().name)\n",
            "a/other.py": "print(thing.name)\n",
        }
    )
    assert references(index, "User.name") == [
        ("a/b/use.py", 3, Match.VIA_MODULE),
        ("a/other.py", 1, Match.NAME_ONLY),
    ]


def test_typescript_path_aliases_barrels_and_jsx():
    index = build(
        {
            "web/tsconfig.base.json": (
                '{"compilerOptions": {"baseUrl": ".", /* x */ "paths": {"@/*": ["src/*"],}}}'
            ),
            "web/tsconfig.json": '{"extends": "./tsconfig.base.json", // "//"\n}',
            "web/src/ui/Button.tsx": "export function Button() {\n  return <b />;\n}\n",
            "web/src/ui/index.ts": 'export * from "./Button.js";\n',
            "web/src/App.tsx": 'import { Button as B } from "@/ui";\n\nexport const a = <B />;\n',
            "web/src/ns.tsx": 'import * as ui from "./ui";\n\nexport const a = <ui.Button />;\n',
        }
    )
    assert references(index, "Button") == [
        ("web/src/App.tsx", 1, Match.IMPORTED),
        ("web/src/App.tsx", 3, Match.IMPORTED),
        ("web/src/ns.tsx", 3, Match.VIA_MODULE),
    ]


def test_default_exports_and_renamed_reexports():
    index = build(
        {
            "lib/make.ts": "export default function make() {}\n",
            "lib/index.ts": 'export { default as create } from "./make";\n',
            "a.ts": 'import whatever from "./lib/make";\n\nwhatever();\n',
            "b.ts": 'import { create } from "./lib";\n\ncreate();\n',
        }
    )
    found = references(index, "make")
    assert ("a.ts", 3, Match.IMPORTED) in found
    assert ("b.ts", 3, Match.IMPORTED) in found


def test_monorepo_packages_and_names_passed_on():
    index = build(
        {
            "packages/core/package.json": '{"name": "@acme/core", "main": "dist/index.js"}',
            "packages/core/src/index.ts": 'export * from "./draw";\n',
            "packages/core/src/draw.ts": "export function draw() {}\n",
            # The nearest tsconfig knows nothing about the package.
            "packages/app/tsconfig.json": "{}",
            "packages/app/a.ts": 'import { draw } from "@acme/core";\n\ndraw();\n',
            "packages/app/b.ts": 'import { draw } from "@acme/core/draw";\n\ndraw();\n',
            "packages/app/kit.ts": (
                'import { draw } from "@acme/core";\n\nexport { draw as paint };\n'
            ),
            "packages/app/c.ts": 'import { paint } from "./kit";\n\npaint();\n',
            "packages/app/d.ts": 'import { draw } from "@other/core";\n\ndraw();\n',
        }
    )
    found = references(index, "draw")
    for path in ("a.ts", "b.ts", "c.ts"):
        assert (f"packages/app/{path}", 3, Match.IMPORTED) in found
    assert ("packages/app/d.ts", 3, Match.NAME_ONLY) in found


def test_wrapped_component_is_indexed_under_its_exported_name():
    index = build({"a.tsx": "export const Row = memo(function Inner() { return <b />; });\n"})
    assert [symbol.name for symbol in index.file("a.tsx").symbols] == ["Row"]


def test_commonjs():
    index = build(
        {
            "lib/one.js": "function one() {}\nmodule.exports = one;\n",
            "lib/many.js": "exports.two = function () {};\n",
            "use.js": (
                'const first = require("./lib/one");\n'
                'const { two: second } = require("./lib/many");\n'
                "first();\nsecond();\n"
            ),
        }
    )
    assert ("use.js", 3, Match.IMPORTED) in references(index, "one")
    assert ("use.js", 4, Match.IMPORTED) in references(index, "two")


def test_imports_of_a_deleted_file_still_resolve():
    index = build({"use.ts": 'import { gone } from "./old";\n\ngone();\n'}, removed={"old.ts"})
    other = build({"old.ts": "export function gone() {}\n"})
    [symbol] = other.find_definitions("gone")
    found = [(r.path, r.line, r.match) for r in index.find_references(symbol)]
    assert found == [("use.ts", 1, Match.IMPORTED), ("use.ts", 3, Match.IMPORTED)]


@pytest.mark.parametrize(
    ("path", "text", "name"),
    [
        ("a.py", "def broken(:\n    pass\n\n\ndef fine():\n    pass\n", "fine"),
        ("a.tsx", "export const broken = ;\n\nfunction fine() { return <b />; }\n", "fine"),
    ],
)
def test_files_with_syntax_errors_are_still_indexed(path: str, text: str, name: str):
    index = build({path: text})
    assert index.file(path).has_errors
    assert index.find_definitions(name)


@pytest.mark.parametrize("config", ["not json", "[]", '{"extends": "./tsconfig.json"}', "{}"])
def test_odd_tsconfig_files_are_harmless(config: str):
    index = build({"tsconfig.json": config, "a.ts": 'import { x } from "@/x";\nx();\n'})
    assert index.file("a.ts") is not None
    assert build({"b.ts": "export const x = 1;\n"}).find_definitions("x")
