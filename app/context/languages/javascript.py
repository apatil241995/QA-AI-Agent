"""JavaScript, JSX, TypeScript and TSX."""

import json
import re
from functools import cached_property
from pathlib import PurePosixPath
from posixpath import normpath

import tree_sitter_javascript
import tree_sitter_typescript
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

_FUNCTION_VALUE = "[(arrow_function) (function_expression) (generator_function)]"
_COMMON = f"""
(function_declaration name: (identifier) @name) @function
(generator_function_declaration name: (identifier) @name) @function
(class_declaration name: (_) @name) @class
(method_definition name: (_) @name) @method
(variable_declarator name: (identifier) @name value: {_FUNCTION_VALUE}) @function
(variable_declarator name: (identifier) @name
  value: (call_expression arguments: (arguments . {_FUNCTION_VALUE}))) @function
(assignment_expression left: (member_expression property: (property_identifier) @name)
  right: {_FUNCTION_VALUE}) @function
(program (lexical_declaration (variable_declarator name: (identifier) @name) @variable))
(program (export_statement
  (lexical_declaration (variable_declarator name: (identifier) @name) @variable)))
(function_expression name: (identifier) @name) @recovered
(import_statement) @import
(export_statement) @export
(variable_declarator name: (_) @target value: (call_expression
  function: (identifier) @callee arguments: (arguments . (string) @module))
  (#eq? @callee "require"))
(variable_declarator name: (_) @target value: (await_expression (call_expression
  function: (import) arguments: (arguments . (string) @module))))
(call_expression function: (import) arguments: (arguments . (string) @dynamic))
(assignment_expression left: (member_expression) @exports right: (identifier) @default
  (#eq? @exports "module.exports"))
"""
_JAVASCRIPT = f"""{_COMMON}
(field_definition property: (_) @name value: {_FUNCTION_VALUE}) @method
"""
_TYPESCRIPT = f"""{_COMMON}
(public_field_definition name: (_) @name value: {_FUNCTION_VALUE}) @method
(abstract_class_declaration name: (_) @name) @class
(interface_declaration name: (_) @name) @interface
(type_alias_declaration name: (_) @name) @type
(enum_declaration name: (_) @name) @enum
(function_signature name: (identifier) @name) @function
"""
_SYMBOL_KINDS = frozenset({"function", "class", "method", "variable", "interface", "type", "enum"})
_CLASS_NODES = frozenset({"class_declaration", "abstract_class_declaration", "class"})
_JSX_EXTENSIONS = frozenset({".jsx", ".tsx"})
_RESOLVE_EXTENSIONS = (".ts", ".tsx", ".d.ts", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
# TypeScript files are imported by the name of the JavaScript they compile to.
_SOURCE_OF = {".js": (".ts", ".tsx"), ".jsx": (".tsx",), ".mjs": (".mts",), ".cjs": (".cts",)}
_JSON_COMMENT_OR_STRING = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)
_JSON_STRING_OR_TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])')


class JavaScriptAdapter(LanguageAdapter):
    name = "javascript"
    extensions = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"})
    identifier_types = frozenset(
        {
            "identifier",
            "property_identifier",
            "type_identifier",
            "shorthand_property_identifier",
            "shorthand_property_identifier_pattern",
        }
    )

    @cached_property
    def _javascript(self) -> Grammar:
        return Grammar(Language(tree_sitter_javascript.language()), _JAVASCRIPT)

    @cached_property
    def _typescript(self) -> Grammar:
        return Grammar(Language(tree_sitter_typescript.language_typescript()), _TYPESCRIPT)

    @cached_property
    def _tsx(self) -> Grammar:
        return Grammar(Language(tree_sitter_typescript.language_tsx()), _TYPESCRIPT)

    def grammar(self, path: str) -> Grammar:
        suffix = PurePosixPath(path).suffix
        if suffix == ".tsx":
            return self._tsx
        return self._typescript if suffix in {".ts", ".mts", ".cts"} else self._javascript

    def index(self, path: str, source: bytes) -> FileIndex:
        grammar = self.grammar(path)
        root = grammar.parse(source)
        suffix = PurePosixPath(path).suffix
        language = "typescript" if suffix in {".ts", ".tsx", ".mts", ".cts"} else "javascript"
        result = FileIndex(path=path, language=language, has_errors=root.has_error)
        symbols: dict[tuple[str, int], Symbol] = {}
        exported: list[ImportedName] = []
        for captures in grammar.matches(root):
            if "recovered" in captures:
                # After a syntax error, the parser can take a declaration for an expression.
                if not root.has_error:
                    continue
                captures = {"function": captures["recovered"], "name": captures["name"]}
            if "import" in captures:
                result.imports.extend(_import_statement(captures["import"][0]))
            elif "export" in captures:
                exported.extend(_export_statement(captures["export"][0], result))
            elif "module" in captures:
                result.imports.append(_require(captures["target"][0], captures["module"][0]))
            elif "dynamic" in captures:
                node = captures["dynamic"][0]
                result.imports.append(Import(module=_string(node), line=line_of(node)))
            elif "default" in captures:
                result.default_export = text_of(captures["default"][0])
            else:
                symbol = _symbol(path, captures)
                known = symbols.get((symbol.name, symbol.start_line))
                # `const f = () => {}` also matches as a plain variable. Keep the specific kind.
                if known is None or known.kind == "variable":
                    symbols[symbol.name, symbol.start_line] = symbol
        result.symbols = list(symbols.values())
        if result.default_export:
            exported.append(ImportedName(result.default_export, "default"))
        result.imports.extend(_passed_on(result.imports, exported))
        return result

    def resolve_import(self, importer: str, module: str, files: RepoFiles) -> str | None:
        if module.startswith("."):
            return _source_file(str(PurePosixPath(importer).parent / module), files)
        return _resolve_alias(importer, module, files) or _resolve_package(module, files)


def _source_file(target: str, files: RepoFiles) -> str | None:
    target = normpath(target)
    if target.startswith(".."):
        return None
    stem, dot, extension = target.rpartition(".")
    compiled = [stem + source for source in _SOURCE_OF.get(dot + extension, ())]
    candidates = [
        target,
        *compiled,
        *(target + suffix for suffix in _RESOLVE_EXTENSIONS),
        *(normpath(f"{target}/index{suffix}") for suffix in _RESOLVE_EXTENSIONS),
    ]
    return next((path for path in candidates if path in files.paths), None)


def _resolve_alias(importer: str, module: str, files: RepoFiles) -> str | None:
    """Resolve through `baseUrl` and `paths` in tsconfig.json or jsconfig.json, nearest first."""
    for folder in PurePosixPath(importer).parents:
        for name in ("tsconfig.json", "jsconfig.json"):
            config = str(folder / name)
            if config in files.paths:
                base, paths = _path_options(config, files)
                for target in _alias_targets(module, base, paths):
                    if found := _source_file(target, files):
                        return found
    return None


def _resolve_package(module: str, files: RepoFiles) -> str | None:
    """Resolve an import of another package in the same monorepo, by its package.json name."""
    parts = module.split("/")
    size = 2 if module.startswith("@") else 1
    folder = files.npm_packages.get("/".join(parts[:size]))
    if folder is None:
        return None
    # package.json points at build output, so look for the source it is built from.
    inner = "/".join(parts[size:])
    for root in (f"{folder}/src", folder):
        if found := _source_file(f"{root}/{inner}", files):
            return found
    return None


def _alias_targets(module: str, base: str | None, paths: dict[str, list[str]]) -> list[str]:
    # An exact pattern wins, then the one with the longest text before the star.
    for pattern in sorted(paths, key=lambda p: ("*" not in p, len(p.split("*")[0])), reverse=True):
        before, star, after = pattern.partition("*")
        if not star and module == pattern:
            return paths[pattern]
        if (
            star
            and module.startswith(before)
            and module.endswith(after)
            and len(module) >= len(before) + len(after)
        ):
            middle = module[len(before) : len(module) - len(after)]
            return [target.replace("*", middle, 1) for target in paths[pattern]]
    return [str(PurePosixPath(base) / module)] if base is not None else []


def _path_options(
    config: str, files: RepoFiles, depth: int = 0
) -> tuple[str | None, dict[str, list[str]]]:
    """`baseUrl` and `paths`, both relative to the repository root, following `extends`."""
    data = _read_json(config, files)
    folder = PurePosixPath(config).parent
    base: str | None = None
    paths: dict[str, list[str]] = {}
    extends = data.get("extends")
    for parent in extends if isinstance(extends, list) else [extends]:
        if isinstance(parent, str) and parent.startswith(".") and depth < 5:
            target = normpath(str(folder / parent))
            target = target if target.endswith(".json") else f"{target}.json"
            if target in files.paths:
                parent_base, parent_paths = _path_options(target, files, depth + 1)
                base = parent_base if parent_base is not None else base
                paths = parent_paths or paths
    options = data.get("compilerOptions")
    if not isinstance(options, dict):
        return base, paths
    if isinstance(options.get("baseUrl"), str):
        base = normpath(str(folder / options["baseUrl"]))
    if isinstance(options.get("paths"), dict):
        root = PurePosixPath(base) if base is not None else folder
        paths = {
            pattern: [str(root / target) for target in targets if isinstance(target, str)]
            for pattern, targets in options["paths"].items()
            if isinstance(targets, list)
        }
    return base, paths


def _read_json(path: str, files: RepoFiles) -> dict:
    """tsconfig files allow comments and trailing commas, which json does not."""
    text = files.read(path) or ""
    text = _JSON_COMMENT_OR_STRING.sub(lambda m: m[0] if m[0].startswith('"') else " ", text)
    text = _JSON_STRING_OR_TRAILING_COMMA.sub(lambda m: m[1] or "", text)
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _symbol(path: str, captures: dict[str, list[Node]]) -> Symbol:
    kind = next(key for key in captures if key in _SYMBOL_KINDS)
    node = captures[kind][0]
    name = text_of(captures["name"][0])
    parent = None
    if kind == "method":
        owner = next((a for a in ancestors(node) if a.type in _CLASS_NODES), None)
        owner_name = owner.child_by_field_name("name") if owner is not None else None
        parent = text_of(owner_name) if owner_name is not None else None
    elif (
        kind == "function" and name[:1].isupper() and PurePosixPath(path).suffix in _JSX_EXTENSIONS
    ):
        kind = "component"
    # For `export const f = ...`, the range and the signature start at `export`.
    outer = node
    while outer.parent is not None and outer.parent.type in {
        "lexical_declaration",
        "variable_declaration",
        "export_statement",
    }:
        outer = outer.parent
    # The members of an interface or enum are its signature, so keep those whole.
    body = None if kind in {"interface", "enum"} else node.child_by_field_name("body")
    value = node.child_by_field_name("value") or node.child_by_field_name("right")
    if body is None and value is not None and kind != "type":
        if value.type == "call_expression":
            arguments = value.child_by_field_name("arguments")
            value = next(iter(arguments.named_children), value) if arguments else value
        body = value.child_by_field_name("body")
    return Symbol(
        name=name,
        kind=kind,
        path=path,
        start_line=line_of(outer),
        end_line=end_line_of(outer),
        signature=signature_of(outer, body),
        parent=parent,
    )


def _string(node: Node) -> str:
    return text_of(node)[1:-1]


def _specifiers(node: Node) -> tuple[ImportedName, ...]:
    names = []
    for child in node.named_children:
        if child.type in {"import_specifier", "export_specifier"}:
            imported = text_of(child.child_by_field_name("name"))
            alias = child.child_by_field_name("alias")
            names.append(ImportedName(imported, text_of(alias) if alias else imported))
    return tuple(names)


def _import_statement(node: Node) -> list[Import]:
    line = line_of(node)
    require = next((c for c in node.named_children if c.type == "import_require_clause"), None)
    if require is not None:  # import x = require("./x")
        local = next((c for c in require.named_children if c.type == "identifier"), None)
        source = require.child_by_field_name("source")
        if local is None or source is None:
            return []
        return [Import(module=_string(source), line=line, namespace=text_of(local))]
    source = node.child_by_field_name("source")
    if source is None:
        return []
    names: list[ImportedName] = []
    namespace = None
    clause = next((c for c in node.named_children if c.type == "import_clause"), None)
    for child in clause.named_children if clause is not None else []:
        if child.type == "identifier":
            names.append(ImportedName("default", text_of(child)))
        elif child.type == "named_imports":
            names.extend(_specifiers(child))
        elif child.type == "namespace_import":
            namespace = text_of(child.named_children[-1])
    return [Import(module=_string(source), line=line, names=tuple(names), namespace=namespace)]


def _passed_on(imports: list[Import], exported: list[ImportedName]) -> list[Import]:
    """Names that are imported and then exported again by a separate statement."""
    found = []
    for item in imports:
        names = tuple(
            ImportedName(name.imported, export.local)
            for name in item.names
            for export in exported
            if export.imported == name.local
        )
        if names and not item.reexport:
            found.append(Import(module=item.module, line=item.line, names=names, reexport=True))
    return found


def _export_statement(node: Node, result: FileIndex) -> tuple[ImportedName, ...]:
    """Record what is exported. Returns local names exported by `export { a, b as c }`."""
    clause = next((c for c in node.named_children if c.type == "export_clause"), None)
    names = _specifiers(clause) if clause is not None else ()
    source = node.child_by_field_name("source")
    if source is not None:
        star = clause is None and not any(c.type == "namespace_export" for c in node.named_children)
        result.imports.append(
            Import(
                module=_string(source), line=line_of(node), names=names, star=star, reexport=True
            )
        )
        return ()
    for name in names:
        if name.local == "default":
            result.default_export = name.imported
    if any(child.type == "default" for child in node.children):
        exported = node.child_by_field_name("value") or node.child_by_field_name("declaration")
        if exported is not None and exported.type == "call_expression":
            # export default memo(Component)
            arguments = exported.child_by_field_name("arguments")
            exported = next(iter(arguments.named_children), None) if arguments else None
        if exported is not None:
            name_node = exported.child_by_field_name("name")
            if exported.type == "identifier":
                name_node = exported
            if name_node is not None:
                result.default_export = text_of(name_node)
    return names


def _require(target: Node, module: Node) -> Import:
    names: list[ImportedName] = []
    namespace = text_of(target) if target.type == "identifier" else None
    if target.type == "object_pattern":
        for child in target.named_children:
            if child.type == "shorthand_property_identifier_pattern":
                names.append(ImportedName(text_of(child), text_of(child)))
            elif child.type == "pair_pattern":
                key, value = child.child_by_field_name("key"), child.child_by_field_name("value")
                if key is not None and value is not None and value.type == "identifier":
                    names.append(ImportedName(text_of(key), text_of(value)))
    return Import(
        module=_string(module), line=line_of(target), names=tuple(names), namespace=namespace
    )
