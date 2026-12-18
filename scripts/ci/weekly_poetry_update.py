"""Weekly update of poetry.lock for everything outside the GPU/ML stack.

Run by .github/workflows/poetry-update.yml. Dependabot's poetry jobs time out on this lock: one
resolution takes 3 to 6 minutes and Dependabot runs one per package. This does the same work with
a single resolution.

``bump`` raises each exact pin in pyproject.toml outside the GPU/ML set to the newest minor or
patch release on PyPI that is at least ``--cooldown-days`` old and supports Python 3.12 and 3.13.
Newer majors are listed in the summary, not applied. It also writes the names of every locked
package outside the GPU/ML set, for one ``poetry update --lock``.

``check`` compares two poetry.lock files and fails if any GPU/ML package changed version, so the
stack that waits for a hardware check never moves here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import re
import sys
import tomllib
from pathlib import Path

import requests  # poetry depends on it, so it's in the workflow's poetry venv
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

# The same patterns as the gpu-ml group in .github/dependabot.yml.
# tokenizers and huggingface-hub touch the Intel and CPU images too (model downloads and integrity
# checks, faster-whisper's tokenizer), so theirs is an A380 and CPU smoke rather than the RTX 5080.
GPU_ML = (
    "openvino*", "torch*", "onnxruntime*", "ctranslate2", "faster-whisper", "transformers",
    "nemo*", "numpy", "nvidia-*", "intel-*", "lightning", "pyannote*", "whisperx", "cuda-*", "triton",
    "tokenizers", "huggingface-hub",
)  # fmt: skip
# Packages on the audio path (decoding, resampling, vocal isolation, the NeMo engine). A change to
# any of them is called out in the pull request, to decide whether it needs an A380 smoke first.
AUDIO_PATH = (
    "audio-separator", "librosa", "soundfile", "soxr", "audioread", "pydub", "ffmpeg-python", "av",
    "scipy", "resampy", "numba", "llvmlite", "onnx-asr", "silero*", "samplerate",
)  # fmt: skip
PYTHONS = ("3.12", "3.13")
_EXACT = re.compile(r"\d+(\.\d+)*")


def _matches(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(name.lower(), pattern) for pattern in patterns)


def is_gpu_ml(name: str) -> bool:
    return _matches(name, GPU_ML)


def _dependency_tables(pyproject: dict) -> list[dict]:
    poetry = pyproject["tool"]["poetry"]
    groups = poetry.get("group", {}).values()
    return [poetry.get("dependencies", {}), *(group.get("dependencies", {}) for group in groups)]


def _spec_version(spec) -> str:
    """A dependency's version string: the spec itself, a table's "version", or "" for anything else
    (a list of constraint tables, a path or a git dependency)."""
    if isinstance(spec, dict):
        spec = spec.get("version")
    return spec if isinstance(spec, str) else ""


def _exact_pin(name: str, spec) -> str | None:
    """The exact version pinned for a dependency, if any."""
    version = _spec_version(spec)
    return version if name != "python" and _EXACT.fullmatch(version) else None


def pinned_versions(pyproject: dict) -> dict[str, str]:
    """Exact pins from the main dependencies and every group, by package name."""
    pins = {}
    for table in _dependency_tables(pyproject):
        pins.update({name: pin for name, spec in table.items() if (pin := _exact_pin(name, spec))})
    return pins


def _uploaded(file: dict) -> dt.datetime:
    return dt.datetime.fromisoformat(file["upload_time_iso_8601"].replace("Z", "+00:00"))


def _supports(file: dict, python: str) -> bool:
    requires = file.get("requires_python")
    return not requires or SpecifierSet(requires).contains(python)


def _live(files: list[dict]) -> list[dict]:
    return [f for f in files if not f.get("yanked")]


def _any_supports(live: list[dict], python: str) -> bool:
    return any(_supports(f, python) for f in live)


def _release_ok(files: list[dict], cutoff: dt.datetime) -> bool:
    """Old enough and usable: its newest file is past the cooldown (a file added late restarts it), and
    each supported Python has a file whose requires_python allows it."""
    live = _live(files)
    old_enough = bool(live) and max(map(_uploaded, live)) <= cutoff
    return old_enough and all(_any_supports(live, python) for python in PYTHONS)


def _parse(text: str) -> Version | None:
    try:
        return Version(text)
    except InvalidVersion:
        return None


def _newer(version: Version | None, now: Version) -> bool:
    return version is not None and not version.is_prerelease and version > now


def _pypi_releases(name: str) -> dict:
    response = requests.get(f"https://pypi.org/pypi/{name}/json", timeout=60)
    response.raise_for_status()
    return response.json()["releases"]


def _max_or_none(versions: list[Version]) -> str | None:
    return str(max(versions)) if versions else None


def newest(name: str, current: str, cutoff: dt.datetime) -> tuple[str | None, str | None]:
    """The newest same-major release and the newest release overall, each only if newer than current."""
    now = Version(current)
    candidates = _candidates(_pypi_releases(name), now, cutoff)
    return _max_or_none([v for v in candidates if v.major == now.major]), _max_or_none(candidates)


def _candidates(releases: dict, now: Version, cutoff: dt.datetime) -> list[Version]:
    """Releases newer than now, not pre-releases, past the cooldown and usable on the supported Pythons."""
    parsed = ((_parse(text), files) for text, files in releases.items())
    return [version for version, files in parsed if _newer(version, now) and _release_ok(files, cutoff)]


def set_pin(text: str, name: str, old: str, new: str) -> str:
    """Rewrite one pin in pyproject.toml's text, in either ``name = "x"`` or inline-table form."""
    pattern = re.compile(rf'^({re.escape(name)}\s*=\s*(?:\{{[^}}\n]*?version\s*=\s*)?)"{re.escape(old)}"', re.M | re.I)
    updated, count = pattern.subn(rf'\g<1>"{new}"', text)
    if count != 1:
        raise SystemExit(f"{name}: expected one pin to rewrite, found {count}")
    return updated


def locked_versions(lock_text: str) -> dict[str, str]:
    """Each package's locked versions, sorted and joined. A name can be locked twice under different
    markers (two nvidia-cublas versions, say), and a change to either must show."""
    versions: dict[str, list[str]] = {}
    for package in tomllib.loads(lock_text).get("package", []):
        versions.setdefault(package["name"], []).append(package["version"])
    return {name: ", ".join(sorted(found)) for name, found in versions.items()}


def _plan_one(name: str, current: str, cutoff: dt.datetime, raised: list, majors: list) -> None:
    minor_or_patch, latest = newest(name, current, cutoff)
    if minor_or_patch:
        raised.append((name, current, minor_or_patch))
    if latest and Version(latest).major > Version(current).major:
        majors.append((name, current, latest))


def _plan(pins: dict[str, str], cutoff: dt.datetime) -> tuple[list, list]:
    """The pins to raise (minor and patch) and the newer majors to list, outside the GPU/ML stack."""
    raised, majors = [], []
    for name, current in sorted(pins.items()):
        if not is_gpu_ml(name):
            _plan_one(name, current, cutoff, raised, majors)
    return raised, majors


def bump(args: argparse.Namespace) -> None:
    pyproject_path = Path(args.pyproject)
    text = pyproject_path.read_text(encoding="utf-8")
    cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(days=args.cooldown_days)
    raised, majors = _plan(pinned_versions(tomllib.loads(text)), cutoff)
    for name, old, new in raised:
        text = set_pin(text, name, old, new)
    pyproject_path.write_text(text, encoding="utf-8")
    names = sorted(n for n in locked_versions(Path(args.lock).read_text(encoding="utf-8")) if not is_gpu_ml(n))
    Path(args.names).write_text("\n".join(names) + "\n", encoding="utf-8")
    Path(args.summary).write_text(_summary(raised, majors, args.cooldown_days), encoding="utf-8")
    print(f"raised {len(raised)} pins, {len(majors)} newer majors left alone, {len(names)} locked names to update")


def _summary(raised: list, majors: list, cooldown_days: int) -> str:
    lines = [
        "Weekly update of poetry.lock for everything outside the GPU/ML stack, in one poetry resolution.",
        "It's never merged automatically. A pull request opened by the workflow starts no CI, so a maintainer",
        "closes and reopens it to run CI and CodeQL. It then merges like any other pull request, on a full CI",
        "pass with review threads clean and a maintainer's OK.",
        f"Releases newer than {cooldown_days} days are left for next week. The GPU/ML stack waits for a hardware check.",
        "",
        "## Raised pins (minor and patch)",
        "",
    ]
    lines += [f"- {n} {a} to {b}" for n, a, b in raised] or ["- none, only packages locked without a pin moved"]
    lines += ["", "## Newer majors, not applied", ""]
    lines += [f"- {n} {a}, {b} is out" for n, a, b in majors] or ["- none"]
    return "\n".join(lines) + "\n"


def _changed(before: dict[str, str], after: dict[str, str], matches) -> list[str]:
    """Packages that match and whose locked version differs between the two locks (added or removed too)."""
    return sorted(n for n in set(before) | set(after) if matches(n) and before.get(n) != after.get(n))


def _append_audio_section(summary_path: str, audio: list[str], before: dict[str, str], after: dict[str, str]) -> None:
    lines = ["", "## Audio path changes", "", "Decide whether these need an A380 smoke before merging.", ""]
    lines += [f"- {n} {before.get(n, 'new')} to {after.get(n, 'removed')}" for n in audio]
    with open(summary_path, "a", encoding="utf-8") as summary:
        summary.write("\n".join(lines) + "\n")


def _is_audio_path(name: str) -> bool:
    return _matches(name, AUDIO_PATH)


def check(args: argparse.Namespace) -> None:
    before = locked_versions(Path(args.before).read_text(encoding="utf-8"))
    after = locked_versions(Path(args.after).read_text(encoding="utf-8"))
    moved = _changed(before, after, is_gpu_ml)
    if moved:
        changes = ", ".join(f"{n} {before.get(n)} to {after.get(n)}" for n in moved)
        sys.exit(f"GPU/ML packages changed, which this update must not do: {changes}")
    print("GPU/ML stack unchanged")
    _report_audio(_changed(before, after, _is_audio_path), args.summary, before, after)


def _report_audio(audio: list[str], summary_path: str | None, before: dict[str, str], after: dict[str, str]) -> None:
    if audio and summary_path:
        _append_audio_section(summary_path, audio, before, after)
    print(f"audio path changes: {', '.join(audio) if audio else 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bump")
    b.add_argument("--pyproject", default="pyproject.toml")
    b.add_argument("--lock", default="poetry.lock")
    b.add_argument("--cooldown-days", type=int, default=5)
    b.add_argument("--names", required=True)
    b.add_argument("--summary", required=True)
    b.set_defaults(func=bump)
    c = sub.add_parser("check")
    c.add_argument("--before", required=True)
    c.add_argument("--after", required=True)
    c.add_argument("--summary", help="append the audio path changes to this pull request body")
    c.set_defaults(func=check)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
