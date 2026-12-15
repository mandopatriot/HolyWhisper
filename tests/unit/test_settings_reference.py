"""docs/SETTINGS.md lists every environment variable the service reads, once, and its links resolve.

The code is read with ``ast``. A direct read is ``os.environ.get``/``pop``/``setdefault``,
``os.getenv``, ``os.environ[...]`` (loads only, not assignments) or ``"X" in os.environ``. A
function that passes one of its parameters (or an f-string or ``+`` built from one) into a read
is a reader too, and so is a function that passes a parameter on to a reader, to any depth: its
calls with a literal name count. Reads whose name can't be worked out from literals are listed by
:func:`unresolved_reads`, and ``docs/SETTINGS.md`` names any that exist.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "docs" / "SETTINGS.md"
_ENV_METHODS = {"get", "pop", "setdefault"}
_ROW = re.compile(r"^\|\s*`([A-Z][A-Z0-9_]*)`\s*\|")
_LINK = re.compile(r"\]\(([^)#\s]+)(?:#([^)\s]+))?\)")

# A name template is a tuple of parts: a str, or ("param", name, upper) for a parameter's value.


def _is_environ(node: ast.AST) -> bool:
    """Whether the node is ``os.environ`` (or a bare imported ``environ``)."""
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (isinstance(node, ast.Name) and node.id == "environ")


def _template(node: ast.AST, params: tuple) -> tuple | None:
    """The name an expression spells, from literals and the enclosing function's parameters, else None."""
    if isinstance(node, (ast.FormattedValue, ast.JoinedStr, ast.BinOp)):
        return _built(node, params)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (node.value,)
    if isinstance(node, ast.Name) and node.id in params:
        return (("param", node.id, False),)
    return _upper(node, params)


def _upper(node: ast.AST, params: tuple) -> tuple | None:
    """``x.upper()`` of a known template, upper-cased (a parameter part is marked to be upper-cased)."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "upper" and not node.args):
        return None
    inner = _template(node.func.value, params)
    return tuple(part.upper() if isinstance(part, str) else (part[0], part[1], True) for part in inner) if inner else None


def _built(node: ast.AST, params: tuple) -> tuple | None:
    """An f-string, one of its fields, or a ``+`` of strings."""
    if isinstance(node, ast.FormattedValue):
        return _template(node.value, params) if node.format_spec is None else None
    if isinstance(node, ast.JoinedStr):
        return _joined([_template(value, params) for value in node.values])
    if isinstance(node.op, ast.Add):
        return _joined([_template(node.left, params), _template(node.right, params)])
    return None


def _joined(parts: list) -> tuple | None:
    """Concatenated templates, or None when any part is unknown."""
    if any(part is None for part in parts):
        return None
    return tuple(item for part in parts for item in part)


def _direct_name_node(node: ast.AST) -> ast.AST | None:
    """The name expression of a direct environment read, else None."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
        if node.func.attr == "getenv" or (node.func.attr in _ENV_METHODS and _is_environ(node.func.value)):
            return node.args[0]
    if isinstance(node, ast.Subscript) and _is_environ(node.value) and isinstance(node.ctx, ast.Load):
        return node.slice
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
        return node.left if _is_environ(node.comparators[0]) else None
    return None


def _strings(node: ast.AST) -> list[str] | None:
    """The strings of a literal tuple, list or set, or the values of a literal dict; else None."""
    items = (
        node.values
        if isinstance(node, ast.Dict)
        else getattr(node, "elts", None) if isinstance(node, (ast.Tuple, ast.List, ast.Set)) else None
    )
    if items is None or not all(isinstance(i, ast.Constant) and isinstance(i.value, str) for i in items):
        return None
    return [i.value for i in items]


def _constants(tree: ast.AST) -> dict[str, list[str]]:
    """Module-level names bound to a literal collection of strings."""
    out = {}
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) and node.value else []
        values = _strings(node.value) if targets else None
        for target in targets:
            if isinstance(target, ast.Name) and values is not None:
                out[target.id] = values
    return out


def _imported(tree: ast.AST, constants: dict[str, dict]) -> dict[str, list[str]]:
    """Literal collections a module imports by name from another scanned module (``from a.b import C``)."""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            source = constants.get(node.module.replace(".", "/") + ".py", {})
            out.update({alias.asname or alias.name: source[alias.name] for alias in node.names if alias.name in source})
    return out


def _loop_values(node: ast.AST, constants: dict) -> dict[str, list[str]]:
    """Loop variables (for statements and comprehensions) that run over a literal or constant collection."""
    out = {}
    for child in ast.walk(node):
        if isinstance(child, (ast.For, ast.comprehension)) and isinstance(child.target, ast.Name):
            values = constants.get(child.iter.id) if isinstance(child.iter, ast.Name) else _strings(child.iter)
            if values is not None:
                out[child.target.id] = values
    return out


def _choices(node: ast.AST, constants: dict, loops: dict) -> list[str] | None:
    """The names an expression can be: a loop variable over literals, or a lookup in a literal dict."""
    if isinstance(node, ast.Name):
        return loops.get(node.id)
    lookup = (
        node.func.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
        else node.value if isinstance(node, ast.Subscript) else None
    )
    return constants.get(lookup.id) if isinstance(lookup, ast.Name) else None


def _callee(node: ast.Call) -> str:
    func = node.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""


def _argument(node: ast.Call, params: tuple, param: str) -> ast.AST | None:
    """The expression a call passes for the callee's parameter ``param``."""
    for keyword in node.keywords:
        if keyword.arg == param:
            return keyword.value
    index = params.index(param) if param in params else -1
    return node.args[index] if 0 <= index < len(node.args) else None


def _substitute(template: tuple, param: str, value: tuple) -> tuple:
    """``template`` with the callee's ``param`` replaced by ``value``."""
    out = []
    for part in template:
        if isinstance(part, tuple) and part[1] == param:
            out.extend(p.upper() if part[2] and isinstance(p, str) else (p[0], p[1], p[2] or part[2]) if part[2] else p for p in value)
        else:
            out.append(part)
    return tuple(out)


class _Scan:
    """Every function's parameters and body, and the readers found among them."""

    def __init__(self, trees: list[tuple[str, ast.AST]]):
        self.trees = trees
        own = {path: _constants(tree) for path, tree in trees}
        self.constants = {path: {**_imported(tree, own), **own[path]} for path, tree in trees}
        self.functions = [
            (node.name, tuple(a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs), node, path)
            for path, tree in trees
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        self.readers: dict[str, set] = {}  # function name -> {(its params, param, template)}
        self._find_readers()

    def reads_in(self, node: ast.AST, params: tuple, path: str):
        """(template or None, position) for every read inside ``node``, with names in terms of ``params``."""
        constants = self.constants[path]
        loops = _loop_values(node, constants)
        for child in ast.walk(node):
            name_node = _direct_name_node(child)
            if name_node is not None:
                template = _template(name_node, params)
                choices = None if template else _choices(name_node, constants, loops)
                for index, value in enumerate(choices or [None]):
                    yield (template if value is None else (value,)), (child.lineno, child.col_offset, index)
            elif isinstance(child, ast.Call):
                for callee_params, param, template in self.readers.get(_callee(child), ()):
                    argument = _argument(child, callee_params, param)
                    value = _template(argument, params) if argument is not None else None
                    yield (_substitute(template, param, value) if value else None), (child.lineno, child.col_offset, -1)

    def all_reads(self):
        """(file, position, kind) for every read: a literal name, "param" inside a reader, or None."""
        for path, tree in self.trees:
            for line, kind in _reads_by_scope(self, path, tree):
                yield path, line, kind

    def _find_readers(self) -> None:
        changed = True
        while changed:
            changed = False
            for name, params, node, path in self.functions:
                for template, _ in self.reads_in(node, params, path):
                    found = {part[1] for part in template or () if isinstance(part, tuple)}
                    if len(found) == 1:
                        entry = (params, found.pop(), template)
                        if entry not in self.readers.setdefault(name, set()):
                            self.readers[name].add(entry)
                            changed = True


def _scan() -> _Scan:
    files = sorted((ROOT / "modules").rglob("*.py")) + [ROOT / "whisper_pro_asr.py"]
    return _Scan([(str(path.relative_to(ROOT)), ast.parse(path.read_text(encoding="utf-8"))) for path in files])


def _kind(template: tuple | None) -> str | None:
    """A literal name, "param" for a name built from a parameter (a reader's own read), or None."""
    if template is None:
        return None
    if all(isinstance(part, str) for part in template):
        return "".join(template)
    return "param"


def _reads_by_scope(scan: _Scan, path: str, tree: ast.AST):
    """(line, kind) for each read, judged in its innermost function (with its parameters), then the module."""
    functions = sorted(
        (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))),
        key=lambda node: node.end_lineno - node.lineno,
    )
    seen = set()
    for node in functions:
        params = tuple(a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs)
        for template, line in scan.reads_in(node, params, path):
            if line not in seen:
                seen.add(line)
                yield line, _kind(template)
    for template, line in scan.reads_in(tree, (), path):
        if line not in seen:
            seen.add(line)
            yield line, _kind(template)


def _all_reads(scan: _Scan):
    """(file, position, kind) for every read in the code."""
    return scan.all_reads()


def env_reads() -> set[str]:
    """Every literal, upper-case environment variable name the service code reads."""
    return {kind for _, _, kind in _all_reads(_scan()) if kind and kind != "param" and kind.isupper()}


def unresolved_reads() -> list[str]:
    """``file:line`` of reads whose name is neither a literal nor built from a reader's parameter."""
    return sorted(f"{path}:{line[0]}" for path, line, kind in _all_reads(_scan()) if kind is None)


def _rows() -> list[str]:
    """The variable names of docs/SETTINGS.md's table rows, in order."""
    return [m.group(1) for line in SETTINGS.read_text(encoding="utf-8").splitlines() if (m := _ROW.match(line))]


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    """The anchors of a Markdown file's headings, outside code blocks."""
    anchors, fence = set(), False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence and (m := re.match(r"^#{1,6}\s+(.*)", line)):
            anchors.add(_slug(m.group(1)))
    return anchors


_CONSTANTS_MODULE = 'KEYS = ["G_LOOPED", "H_LOOPED"]\n'
_SOURCE = """
import os
from modules.core.consts import KEYS
PATHS = {"x": "I_DICT_VALUE"}
os.environ.get("A_READ")
os.getenv("B_READ")
os.environ["C_READ"]
os.environ["D_WRITE"] = "1"
"F_READ" in os.environ
def _flag(name, default):
    return os.environ.get(name, default) == "true"
def _switch(name):
    return _flag(name, "false")
def unit_limit(kind):
    return _switch(f"MAX_{kind.upper()}_UNITS")
_flag("E_READ", "1")
unit_limit("cuda")
for key in KEYS:
    os.environ.get(key)
os.environ.get(PATHS.get("x", ""))
os.environ.get(compute())
"""


def _scan_of(sources: dict[str, str]) -> _Scan:
    """A scan of the given ``{path: source}`` modules."""
    return _Scan([(path, ast.parse(source)) for path, source in sources.items()])


def test_the_collector_follows_helpers_loops_and_constants_and_skips_writes():
    """Direct reads, helpers to any depth (f-strings too), literal loops, dict and imported constants; no writes."""
    scan = _scan_of({"modules/core/consts.py": _CONSTANTS_MODULE, "modules/example.py": _SOURCE})
    names = {kind for _, _, kind in _all_reads(scan) if kind and kind != "param"}
    assert names == {"A_READ", "B_READ", "C_READ", "E_READ", "F_READ", "G_LOOPED", "H_LOOPED", "I_DICT_VALUE", "MAX_CUDA_UNITS"}
    assert {"_flag", "_switch", "unit_limit"} <= set(scan.readers)


def test_a_read_whose_name_cant_be_worked_out_is_reported():
    """``os.environ.get(compute())`` has no literal name, so it's listed rather than silently dropped."""
    scan = _scan_of({"modules/core/consts.py": _CONSTANTS_MODULE, "modules/example.py": _SOURCE})
    unresolved = [line for path, line, kind in _all_reads(scan) if kind is None]
    assert [line[0] for line in unresolved] == [_SOURCE.count("\n", 0, _SOURCE.index("compute()")) + 1]


def test_the_service_code_has_no_unresolved_reads():
    """Every read in the service code resolves to a literal name, so the row checks below see them all."""
    assert not unresolved_reads()


def test_every_variable_the_code_reads_has_a_row():
    """A new environment read without a row fails here."""
    missing = sorted(env_reads() - set(_rows()))
    assert not missing, f"add these to docs/SETTINGS.md: {missing}"


def test_every_row_is_a_variable_the_code_still_reads():
    """A row for a variable the code dropped fails here."""
    stale = sorted(set(_rows()) - env_reads())
    assert not stale, f"no longer read by the code, remove from docs/SETTINGS.md: {stale}"


def test_each_variable_has_exactly_one_row():
    """One copy of each fact: no variable is listed twice."""
    rows = _rows()
    assert len(rows) == len(set(rows)), sorted({n for n in rows if rows.count(n) > 1})


@pytest.mark.parametrize("target,anchor", sorted(set(_LINK.findall(SETTINGS.read_text(encoding="utf-8")))))
def test_links_resolve(target: str, anchor: str):
    """Each link points at an existing file and, with an anchor, an existing heading."""
    path = (SETTINGS.parent / target).resolve()
    assert path.is_file(), target
    if anchor:
        assert anchor in _anchors(path), f"{target}#{anchor}"
