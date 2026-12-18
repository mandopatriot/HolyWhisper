"""Fail the build when installed packages don't satisfy each other's requirements.

Like ``pip check``, but it can look at one ``--target`` directory alone, and it accepts packages
the build removes on purpose. The WhisperX stack is installed with ``--no-deps`` into its own
directory, so pip never checks that its lock is consistent. A single-package bump there (one
opentelemetry package without the rest of its family) would otherwise ship without an error.

Usage:
  check_requirements.py [--path DIR] [--allow-missing NAME ...] [--allow-version-mismatch NAME:REQUIRED:INSTALLED ...]

--path            check only the distributions in DIR (default: everything on sys.path)
--allow-missing   a package the build removes deliberately (diffq, onnxruntime*). A requirement
                  on it isn't an error when it's absent, but a wrong version still is.
--allow-version-mismatch  an exact NAME:REQUIRED:INSTALLED triple to accept, e.g.
                  nvidia-cublas:==13.1.1.3.*:13.6.1.10. Any other installed version fails again.
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
from importlib import metadata

try:
    from packaging.markers import default_environment
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name
except ImportError:  # the build stages have pip, which vendors packaging
    from pip._vendor.packaging.markers import default_environment
    from pip._vendor.packaging.requirements import InvalidRequirement, Requirement
    from pip._vendor.packaging.utils import canonicalize_name


def installed(path: str | None) -> dict[str, metadata.Distribution]:
    dists = metadata.distributions(path=[path]) if path else metadata.distributions()
    found = {}
    for dist in dists:
        name = dist.metadata["Name"]
        if name:
            found.setdefault(canonicalize_name(name), dist)
    return found


def _parsed(dist: metadata.Distribution):
    """Each Requires-Dist entry as (requirement, None), or (None, text) for one that can't be parsed."""
    for text in dist.requires or []:
        try:
            yield Requirement(text), None
        except InvalidRequirement:
            yield None, text


def _applies(requirement: Requirement, extras: set[str]) -> bool:
    """True when the marker holds here, with no extra or with one of the extras asked of the package."""
    if requirement.marker is None:
        return True
    base = default_environment()
    return any(requirement.marker.evaluate(dict(base, extra=extra)) for extra in ("", *sorted(extras)))


def _extras_requested_by(dist: metadata.Distribution, own_extras: set[str]):
    for requirement, _text in _parsed(dist):
        if requirement is not None and requirement.extras and _applies(requirement, own_extras):
            yield canonicalize_name(requirement.name), set(requirement.extras)


def _add_requested_extras(dists: dict[str, metadata.Distribution], extras: dict[str, set[str]]) -> bool:
    before = sum(len(found) for found in extras.values())
    for name, dist in dists.items():
        for wanted, asked in _extras_requested_by(dist, extras.get(name, set())):
            extras.setdefault(wanted, set()).update(asked)
    return sum(len(found) for found in extras.values()) != before


def requested_extras(dists: dict[str, metadata.Distribution]) -> dict[str, set[str]]:
    """The extras installed packages ask of each other (pkg[extra]), followed until no new ones appear."""
    extras: dict[str, set[str]] = {}
    while _add_requested_extras(dists, extras):
        pass
    return extras


def _dist_issues(dist, dists, extras: set[str], allow_missing: list[str]):
    for requirement, text in _parsed(dist):
        if requirement is None:
            yield f"has a requirement that can't be parsed: {text!r}"
        elif _applies(requirement, extras):
            issue = _check(requirement, dists, allow_missing)
            if issue:
                yield f"requires {requirement}, {issue}"


def problems(dists: dict[str, metadata.Distribution], allow_missing: list[str]) -> list[str]:
    extras = requested_extras(dists)
    found = []
    for name, dist in sorted(dists.items()):
        found += [f"{name} {dist.version} {issue}" for issue in _dist_issues(dist, dists, extras.get(name, set()), allow_missing)]
    return found


def _missing(name: str, allow_missing: list[str]) -> str | None:
    allowed = any(fnmatch.fnmatch(name, canonicalize_name(pattern)) for pattern in allow_missing)
    return None if allowed else "which is not installed"


def _mismatch_allowed(requirement: Requirement, installed: str, allowed: list[str]) -> bool:
    """True for an exact NAME:REQUIRED:INSTALLED triple from --allow-version-mismatch."""
    key = f"{canonicalize_name(requirement.name)}:{requirement.specifier}:{installed}"
    return key in allowed


def _check(requirement: Requirement, dists: dict[str, metadata.Distribution], allow_missing: list[str]) -> str | None:
    wanted = canonicalize_name(requirement.name)
    dist = dists.get(wanted)
    if dist is None:
        return _missing(wanted, allow_missing)
    if requirement.specifier.contains(dist.version, prereleases=True) or _mismatch_allowed(requirement, dist.version, ALLOWED_MISMATCHES):
        return None
    return f"but {dist.version} is installed"


#: Exact version mismatches the build accepts, as NAME:REQUIRED:INSTALLED, set from --allow-version-mismatch.
ALLOWED_MISMATCHES: list[str] = []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path")
    parser.add_argument("--allow-missing", nargs="*", default=[])
    parser.add_argument("--allow-version-mismatch", nargs="*", default=[])
    args = parser.parse_args()
    ALLOWED_MISMATCHES[:] = args.allow_version_mismatch
    dists = installed(args.path)
    found = problems(dists, args.allow_missing)
    where = args.path or "sys.path"
    if found:
        print(f"check_requirements: {len(found)} unmet requirement(s) in {where}:", *found, sep="\n  ")
        sys.exit(1)
    print(f"check_requirements: {len(dists)} packages in {where}, every requirement met")


if __name__ == "__main__":
    main()
