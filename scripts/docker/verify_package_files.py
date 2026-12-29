"""Fail the build when an installed package file isn't the one its package brought.

Every wheel names the SHA-256 of its files in RECORD. poetry.lock holds two versions of a few NVIDIA packages
(see check_requirements.py's --allow-version-mismatch in the Dockerfile), and both write the same paths. When both
were written at once, a library came out as a mixture of the two and crashed, or didn't crash and would have shipped.

A path that two versions of a package bring must match the newer version. A path that different packages bring with
different contents fails. A missing file fails, apart from what strip_build_artifacts.sh removes and what is named here.

Usage:
  verify_package_files.py [--removed DIR ...] [--changed PATH ...] [SITE ...]

--removed  a top folder of the packages that this image drops on purpose (nvidia, triton on the CPU build of torch)
--changed  the exact path of a file the build changes on purpose, as RECORD names it. It must still be there.
SITE       the folders to check (default: the environment's packages and each runtime in /app/libs)
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import sys
import sysconfig
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

try:
    from packaging.version import Version
except ImportError:  # the build stages have pip, which vendors packaging
    from pip._vendor.packaging.version import Version

#: What strip_build_artifacts.sh removes from every package. Keep the two in step.
STRIPPED_SUFFIXES = (".pyc", ".pyo", ".a")
STRIPPED_FOLDERS = ("torch/test/", "torch/include/")
STRIPPED_TESTS = {"test", "tests"}
STRIPPED_TESTS_DEPTH = 3


@dataclass
class Result:
    """What the check of one or more folders found."""

    checked: int = 0
    removed: int = 0
    twice: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def owners(site: Path) -> dict[str, dict[str, dict[Version, str]]]:
    """{path: {package: {version: the file's SHA-256 as RECORD writes it}}} for every file with one."""
    found: dict[str, dict[str, dict[Version, str]]] = defaultdict(lambda: defaultdict(dict))
    for record in sorted(site.glob("*.dist-info/RECORD")):
        name, version = record.parent.name.removesuffix(".dist-info").rsplit("-", 1)
        with record.open(newline="", encoding="utf-8") as lines:
            for path, digest, _size in csv.reader(lines):
                if digest.startswith("sha256="):
                    found[path][name][Version(version)] = digest.removeprefix("sha256=")
    return found


def digest_of(path: Path) -> str:
    """The file's SHA-256 in RECORD's spelling."""
    with path.open("rb") as file:
        return base64.urlsafe_b64encode(hashlib.file_digest(file, "sha256").digest()).decode().rstrip("=")


def located(site: Path, path: str) -> Path:
    """Where the file is. ``pip install --target DIR`` puts scripts into DIR/bin, while RECORD keeps ../../bin."""
    script = path.removeprefix("../../bin/")
    return site / "bin" / script if script != path else site / path


def stripped(path: str) -> bool:
    """Whether strip_build_artifacts.sh removes ``path`` from the packages."""
    folders = path.split("/")[:-1][:STRIPPED_TESTS_DEPTH]
    return path.endswith(STRIPPED_SUFFIXES) or path.startswith(STRIPPED_FOLDERS) or not STRIPPED_TESTS.isdisjoint(folders)


def newest(brought: dict[str, dict[Version, str]]) -> dict[str, str]:
    """{package with its newest version: that version's checksum}."""
    return {f"{name} {max(versions)}": versions[max(versions)] for name, versions in brought.items()}


def wrong(path: Path, brought: dict[str, dict[Version, str]]) -> str:
    """Why the file at ``path`` isn't the right one, or an empty text."""
    wanted = newest(brought)
    if len(set(wanted.values())) > 1:
        return f"brought with different contents by {', '.join(wanted)}"
    actual = digest_of(path)
    if actual in wanted.values():
        return ""
    older = _with_digest(brought, actual)
    return f"comes from {older[0]}, not from {', '.join(wanted)}" if older else f"matches no package that brings it ({', '.join(wanted)})"


def _with_digest(brought: dict[str, dict[Version, str]], digest: str) -> list[str]:
    """The packages, with their versions, that bring the file with this checksum."""
    return [f"{name} {version}" for name, versions in brought.items() for version, theirs in versions.items() if theirs == digest]


def check(site: Path, removed: tuple[str, ...], changed: set[str], result: Result) -> None:
    """Compare every file of ``site``'s packages with its checksum, and add what was found to ``result``."""
    for path, brought in owners(site).items():
        file = located(site, path)
        if not file.is_file():
            _missing(path, removed, result)
            continue
        result.checked += 1
        if _in_two_versions(brought):
            result.twice.append(path)
        if path not in changed:
            _compare(path, file, brought, result)


def _compare(path: str, file: Path, brought: dict[str, dict[Version, str]], result: Result) -> None:
    reason = wrong(file, brought)
    if reason:
        result.errors.append(f"{path}: {reason}")


def _in_two_versions(brought: dict[str, dict[Version, str]]) -> bool:
    """Whether two versions of one package bring the file with different contents."""
    return any(len(set(versions.values())) > 1 for versions in brought.values())


def _missing(path: str, removed: tuple[str, ...], result: Result) -> None:
    if stripped(path) or path.startswith(removed):
        result.removed += 1
    else:
        result.errors.append(f"{path}: missing")


def default_sites() -> list[Path]:
    """The environment's packages, and each ONNX Runtime build that this image has."""
    return [Path(sysconfig.get_path("purelib")), *sorted(Path("/app/libs").glob("*/"))]


def main(argv: list[str] | None = None) -> int:
    """Check the folders and report, with :func:`_report`'s exit code."""
    parser = argparse.ArgumentParser(description="Compare installed package files with their packages' checksums.")
    parser.add_argument("sites", nargs="*", type=Path, metavar="SITE")
    parser.add_argument("--removed", action="append", default=[], metavar="DIR")
    parser.add_argument("--changed", action="append", default=[], metavar="PATH")
    args = parser.parse_args(argv)
    result, removed = Result(), tuple(f"{folder}/" for folder in args.removed)
    for site in args.sites or default_sites():
        check(site, removed, set(args.changed), result)
    return _report(result)


def _report(result: Result) -> int:
    """Print what was found. 1 when a file is wrong or missing, or when there was nothing to check."""
    for error in result.errors:
        print(f"verify_package_files: {error}", file=sys.stderr)
    print(
        f"verify_package_files: {result.checked} files checked, {len(result.twice)} of them brought in two versions, "
        f"{result.removed} removed on purpose, {len(result.errors)} wrong"
    )
    return int(bool(result.errors) or not result.checked)


if __name__ == "__main__":
    sys.exit(main())
