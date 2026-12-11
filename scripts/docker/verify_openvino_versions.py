#!/usr/bin/env python3
"""Fail the image build when Python imports a different OpenVINO than pip installed.

The OpenVINO runtime base image puts its own Python packages on ``PYTHONPATH``. When the
base and the ``pyproject.toml`` pins differ, the base's copy shadows the pinned wheels:
``all-fixes-89103ae`` pinned openvino / openvino-genai 2026.5.1 and imported 2026.3.1,
so a release fix that was pinned never ran and nobody could tell from the build. This
script runs in the image with the runtime's environment and compares, per package, the
version the import reports with the version pip recorded for the installed wheel.
"""

from __future__ import annotations

import importlib
import importlib.metadata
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


def same_release(imported: str, installed: str) -> bool:
    """``2026.5.1`` matches ``2026.5.1`` and ``2026.5.1-23000-abc``, not ``2026.5.10``."""
    return bool(installed) and (imported == installed or imported.startswith(installed + "-"))


def mismatches(packages=PACKAGES, *, import_module=importlib.import_module, dist_version=installed_wheel_version) -> list[str]:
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
