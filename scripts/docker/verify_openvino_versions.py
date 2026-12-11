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

#: (import name, distribution name) for every OpenVINO package the engines import.
PACKAGES = (
    ("openvino", "openvino"),
    ("openvino_genai", "openvino-genai"),
    ("openvino_tokenizers", "openvino-tokenizers"),
)


def mismatches(packages=PACKAGES, *, import_module=importlib.import_module, dist_version=importlib.metadata.version) -> list[str]:
    """One line per package whose imported version does not start with its installed wheel's."""
    problems = []
    for module_name, dist_name in packages:
        installed = dist_version(dist_name)
        module = import_module(module_name)
        imported = str(getattr(module, "__version__", ""))
        if not imported.startswith(installed):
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
