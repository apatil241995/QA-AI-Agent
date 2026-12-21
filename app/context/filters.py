"""Which files are not worth a reviewer's attention."""

import re
from pathlib import PurePosixPath

_LOCK_FILES = frozenset(
    {
        "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "bun.lock",
        "bun.lockb", "poetry.lock", "pipfile.lock", "uv.lock", "pdm.lock", "composer.lock",
        "cargo.lock", "go.sum", "gemfile.lock",
    }
)  # fmt: skip
_VENDORED_DIRS = frozenset(
    {
        "node_modules", "bower_components", "vendor", "third_party", "site-packages", ".venv",
        "venv", "__pycache__", ".yarn",
    }
)  # fmt: skip
_BUILD_DIRS = frozenset({"dist", "build", "out", "coverage", ".next", ".nuxt", "__generated__"})
_GENERATED_NAME = re.compile(
    r"\.min\.(js|css)$|\.(map|snap)$|\.generated\.\w+$|_pb2(_grpc)?\.pyi?$|\.pb\.(ts|js)$"
)


def skip_reason(path: str) -> str | None:
    """Why a file is left out of reviews and the index, or None to keep it."""
    pure = PurePosixPath(path.lower())
    folders = set(pure.parts[:-1])
    if pure.name in _LOCK_FILES:
        return "lock file"
    if folders & _VENDORED_DIRS:
        return "third-party code"
    if folders & _BUILD_DIRS or _GENERATED_NAME.search(pure.name):
        return "generated file"
    return None
