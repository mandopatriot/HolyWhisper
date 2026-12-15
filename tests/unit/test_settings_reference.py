"""docs/SETTINGS.md lists every environment variable the service reads, once, and its links resolve.

The code is read with ``ast`` for literal variable names passed to ``os.environ.get``/``pop``/
``setdefault``, ``os.getenv``, ``os.environ[...]`` (reads only, not assignments), ``"X" in
os.environ``, and any ``*_env("X", ...)`` helper. A variable read only under a computed name can't
be found this way; those are rare and reviewed by hand.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "docs" / "SETTINGS.md"
_READERS = {"get", "getenv", "pop", "setdefault"}
_ROW = re.compile(r"^\|\s*`([A-Z][A-Z0-9_]*)`\s*\|")
_LINK = re.compile(r"\]\(([^)#\s]+)(?:#([^)\s]+))?\)")


def _literal(node: ast.AST) -> str | None:
    """The string value of a constant node, else None."""
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_environ(node: ast.AST) -> bool:
    """Whether the node is ``os.environ`` (or a bare imported ``environ``)."""
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (isinstance(node, ast.Name) and node.id == "environ")


def _call_name(node: ast.Call) -> str | None:
    """The variable name a reading call passes, else None."""
    func = node.func
    if not node.args:
        return None
    if isinstance(func, ast.Attribute) and func.attr in _READERS and (_is_environ(func.value) or func.attr == "getenv"):
        return _literal(node.args[0])
    helper = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    return _literal(node.args[0]) if helper.endswith("_env") else None


def _read_name(node: ast.AST) -> str | None:
    """The variable name this node reads from the environment, else None."""
    if isinstance(node, ast.Call):
        return _call_name(node)
    if isinstance(node, ast.Subscript) and _is_environ(node.value) and isinstance(node.ctx, ast.Load):
        return _literal(node.slice)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
        return _literal(node.left) if _is_environ(node.comparators[0]) else None
    return None


def env_reads() -> set[str]:
    """Every literal, upper-case environment variable name the service code reads."""
    files = sorted((ROOT / "modules").rglob("*.py")) + [ROOT / "whisper_pro_asr.py"]
    names = set()
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = _read_name(node)
            if name and name.isupper():
                names.add(name)
    return names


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


def test_the_collector_finds_reads_and_skips_writes():
    """Reads count in every form the code uses; an assignment does not."""
    source = "\n".join(
        [
            "import os",
            'os.environ.get("A_READ")',
            'os.getenv("B_READ")',
            'os.environ["C_READ"]',
            'os.environ["D_WRITE"] = "1"',
            'float_env("E_READ", 1.0)',
            '"F_READ" in os.environ',
        ]
    )
    names = {name for node in ast.walk(ast.parse(source)) if (name := _read_name(node))}
    assert names == {"A_READ", "B_READ", "C_READ", "E_READ", "F_READ"}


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
