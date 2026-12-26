"""The image build's check for executable stacks (scripts/docker/clear_execstack.sh), with a stand-in for patchelf."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/docker/clear_execstack.sh"
#: A library here is a text file with its mark: "-" is clear, "X" is set, "stuck" can't be cleared.
PATCHELF = """#!/bin/sh
mark=$(cat "$2")
case "$1" in
--print-execstack) test "$mark" = stuck && mark=X; echo "execstack: $mark" ;;
--clear-execstack) echo "$2" >>"$WRITTEN"; test "$mark" = stuck || echo - >"$2" ;;
esac
"""

pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")


def _check(tmp_path, marks):
    """Run the script over libraries with ``marks``: (its result, the names of the files it wrote)."""
    tools, libraries, written = tmp_path / "bin", tmp_path / "site packages", tmp_path / "written"
    for folder in (tools, libraries):
        folder.mkdir()
    (tools / "patchelf").write_text(PATCHELF)
    (tools / "patchelf").chmod(0o755)
    for name, mark in marks.items():
        (libraries / name).write_text(mark)
    written.touch()
    env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "WRITTEN": str(written)}
    done = subprocess.run(["sh", str(SCRIPT), str(libraries)], env=env, capture_output=True, text=True, check=False)
    return done, [Path(line).name for line in written.read_text().splitlines()]


def test_only_a_library_with_the_mark_is_written(tmp_path):
    """A written file is stored once more in the image's layer, so the others stay as they are."""
    done, written = _check(tmp_path, {"a.so": "-", "b.so.1": "X", "readme.txt": "X"})
    assert (done.returncode, written) == (0, ["b.so.1"]), done.stderr
    assert "2 libraries checked, 1 cleared" in done.stdout


def test_a_library_that_keeps_the_mark_fails_the_build(tmp_path):
    """The build must not ship what it could not clear."""
    done, _ = _check(tmp_path, {"a.so": "stuck"})
    assert done.returncode == 1
    assert "not confirmed cleared" in done.stderr


def test_nothing_to_check_fails_the_build(tmp_path):
    """The packages moved to /opt/venv once, and the check went on passing over an empty folder."""
    done, _ = _check(tmp_path, {"readme.txt": "-"})
    assert done.returncode == 1
    assert "No shared library found" in done.stderr


def test_it_looks_where_the_packages_are():
    """The base image's environment and the ONNX Runtime builds."""
    assert "ENV VIRTUAL_ENV=/opt/venv" in (ROOT / "docker/base.Dockerfile").read_text()
    assert "set -- /opt/venv/lib/python3.*/ /app/libs/" in SCRIPT.read_text()
