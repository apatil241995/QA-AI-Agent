from functools import cached_property
from pathlib import PurePosixPath

import tree_sitter_python
from tree_sitter import Language, Node

from app.context.languages.base import (
    FileIndex,
    Grammar,
    Import,
    ImportedName,
    LanguageAdapter,
    RepoFiles,
    Symbol,
    ancestors,
    end_line_of,
    line_of,
    signature_of,
    text_of,
)

_QUERY = """
(function_definition name: (identifier) @name) @function
(class_definition name: (identifier) @name) @class
(module (expression_statement (assignment left: (identifier) @name) @variable))
(import_statement) @import
(import_from_statement) @import_from
"""


class PythonAdapter(LanguageAdapter):
    name = "python"
    extensions = frozenset({".py", ".pyi"})
    identifier_types = frozenset({"identifier"})

    @cached_property
    def _grammar(self) -> Grammar:
        return Grammar(Language(tree_sitter_python.language()), _QUERY)

    def grammar(self, path: str) -> Grammar:
        return self._grammar

    def index(self, path: str, source: bytes) -> FileIndex:
        root = self._grammar.parse(source)
        result = FileIndex(path=path, language=self.name, has_errors=root.has_error)
        for captures in self._grammar.matches(root):
            if "import" in captures:
                result.imports.extend(_plain_imports(captures["import"][0]))
            elif "import_from" in captures:
                result.imports.append(_from_import(captures["import_from"][0]))
            else:
                result.symbols.append(_symbol(path, captures))
        return result

    def resolve_import(self, importer: str, module: str, files: RepoFiles) -> str | None:
        dots = len(module) - len(module.lstrip("."))
        parts = [part for part in module[dots:].split(".") if part]
        folder = PurePosixPath(importer).parent
        if dots:
            for _ in range(dots - 1):
                if folder == folder.parent:
                    return None
                folder = folder.parent
            return _module_file(folder, parts, files)
        # The import root is unknown, so try the importer's own folders outwards, then src/.
        for root in (folder, *folder.parents, PurePosixPath("src")):
            found = _module_file(root, parts, files)
            if found and found != importer:
                return found
        return None

    def resolve_submodule(
        self, importer: str, module: str, name: str, files: RepoFiles
    ) -> str | None:
        separator = "" if module.endswith(".") else "."
        return self.resolve_import(importer, f"{module}{separator}{name}", files)


def _module_file(root: PurePosixPath, parts: list[str], files: RepoFiles) -> str | None:
    target = root.joinpath(*parts)
    candidates = [target / "__init__.py", target / "__init__.pyi"]
    if parts:
        candidates = [
            target.with_name(f"{target.name}.py"),
            target.with_name(f"{target.name}.pyi"),
            *candidates,
        ]
    return next((str(path) for path in candidates if str(path) in files.paths), None)


def _symbol(path: str, captures: dict[str, list[Node]]) -> Symbol:
    kind = next(key for key in captures if key != "name")
    node = captures[kind][0]
    owner = next(
        (a for a in ancestors(node) if a.type in {"class_definition", "function_definition"}), None
    )
    parent = None
    if owner is not None and kind != "variable":
        parent = text_of(owner.child_by_field_name("name"))
        if kind == "function" and owner.type == "class_definition":
            kind = "method"
    # Include decorators in the range: changing one changes the function.
    outer = node
    if node.parent is not None and node.parent.type == "decorated_definition":
        outer = node.parent
    return Symbol(
        name=text_of(captures["name"][0]),
        kind=kind,
        path=path,
        start_line=line_of(outer),
        end_line=end_line_of(outer),
        signature=signature_of(outer, node.child_by_field_name("body")),
        parent=parent,
    )


def _plain_imports(node: Node) -> list[Import]:
    found = []
    for child in node.children_by_field_name("name"):
        if child.type == "aliased_import":
            module = text_of(child.child_by_field_name("name"))
            namespace = text_of(child.child_by_field_name("alias"))
        else:
            module = namespace = text_of(child)
        found.append(Import(module=module, line=line_of(node), namespace=namespace))
    return found


def _from_import(node: Node) -> Import:
    names = []
    for child in node.children_by_field_name("name"):
        if child.type == "aliased_import":
            imported = text_of(child.child_by_field_name("name"))
            names.append(ImportedName(imported, text_of(child.child_by_field_name("alias"))))
        else:
            names.append(ImportedName(text_of(child), text_of(child)))
    return Import(
        module=text_of(node.child_by_field_name("module_name")),
        line=line_of(node),
        names=tuple(names),
        star=any(child.type == "wildcard_import" for child in node.children),
        reexport=True,
    )
