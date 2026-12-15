#!/usr/bin/env python3
"""Fail the image build when Python imports a different OpenVINO than pip installed.

The OpenVINO runtime base image puts its own Python packages on ``PYTHONPATH``. When the
base and the ``pyproject.toml`` pins differ, the base's copy shadows the pinned wheels:
``all-fixes-89103ae`` pinned openvino / openvino-genai 2026.5.1 and imported 2026.3.1,
so a release fix that was pinned never ran and nobody could tell from the build. This
script runs in the image with the runtime's environment and compares, per package, the
version the import reports with the version pip recorded for the installed wheel.

Where the image removed pip's wheel because the base's copy shadows it (``openvino``: the
Dockerfile uninstalls it to save ~180 MB), the expected release is the one another installed
wheel pins it to (``openvino-tokenizers`` requires ``openvino~=2026.5.1.dev``).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re
import sys
import sysconfig

#: (import name, distribution name) for every OpenVINO package the engines import.
PACKAGES = (
    ("openvino", "openvino"),
    ("openvino_genai", "openvino-genai"),
    ("openvino_tokenizers", "openvino-tokenizers"),
)


def installed_wheel_version(dist_name: str) -> str:
    """The version pip installed into this interpreter's own site-packages.

    Read from the venv's purelib only, never from the first metadata on ``sys.path``: with
    ``PYTHONPATH`` in front, that could be the shadowing package's own metadata.
    """
    site = sysconfig.get_paths()["purelib"]
    found = next(iter(importlib.metadata.distributions(name=dist_name, path=[site])), None)
    return found.version if found else ""


_PIN = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*(?:~=|==)\s*([0-9]+(?:\.[0-9]+)*)")


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pinned_release(requirement: str, dist_name: str) -> str:
    """The release ``requirement`` pins ``dist_name`` to (``~=`` or ``==``, no marker), or ""."""
    found = _PIN.match(requirement)
    if not found or ";" in requirement or _normal(found.group(1)) != _normal(dist_name):
        return ""
    return found.group(2)


def _venv_requirements():
    """Every requirement line of every wheel in this interpreter's own site-packages."""
    for dist in importlib.metadata.distributions(path=[sysconfig.get_paths()["purelib"]]):
        yield from dist.requires or []


def pinned_by_dependents(dist_name: str) -> str:
    """The release another wheel in the venv pins ``dist_name`` to, or ""."""
    for requirement in _venv_requirements():
        pin = _pinned_release(requirement, dist_name)
        if pin:
            return pin
    return ""


def expected_version(dist_name: str) -> str:
    """The installed wheel's version, or, where the image removed the wheel, the release its dependents pin."""
    return installed_wheel_version(dist_name) or pinned_by_dependents(dist_name)


def same_release(imported: str, installed: str) -> bool:
    """``2026.5.1`` matches ``2026.5.1`` and ``2026.5.1-23000-abc``, not ``2026.5.10``."""
    return bool(installed) and (imported == installed or imported.startswith(installed + "-"))


def mismatches(packages=PACKAGES, *, import_module=importlib.import_module, dist_version=expected_version) -> list[str]:
    """One line per package whose imported version is not its installed wheel's release."""
    problems = []
    for module_name, dist_name in packages:
        installed = dist_version(dist_name)
        module = import_module(module_name)
        imported = str(getattr(module, "__version__", ""))
        if not same_release(imported, installed):
            problems.append(
                f"{module_name}: imports {imported or 'no version'} from {getattr(module, '__file__', '?')}, pip installed {installed}"
            )
    return problems


def main() -> int:
    problems = mismatches()
    for line in problems:
        print(f"[verify_openvino_versions] {line}", file=sys.stderr)
    if problems:
        print("[verify_openvino_versions] the runtime base and the pyproject pins disagree; move them together", file=sys.stderr)
        return 1
    print("[verify_openvino_versions] imported OpenVINO packages match the installed wheels")
    return 0


if __name__ == "__main__":
    sys.exit(main())
