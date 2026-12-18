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
GPU_ML = (
    "openvino*", "torch*", "onnxruntime*", "ctranslate2", "faster-whisper", "transformers",
    "nemo*", "numpy", "nvidia-*", "intel-*", "lightning", "pyannote*", "whisperx", "cuda-*", "triton",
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


def pinned_versions(pyproject: dict) -> dict[str, str]:
    """Exact pins from the main dependencies and every group, by package name."""
    poetry = pyproject["tool"]["poetry"]
    tables = [poetry.get("dependencies", {})]
    tables += [group.get("dependencies", {}) for group in poetry.get("group", {}).values()]
    pins = {}
    for table in tables:
        for name, spec in table.items():
            version = spec if isinstance(spec, str) else spec.get("version", "")
            if name != "python" and _EXACT.fullmatch(version):
                pins[name] = version
    return pins


def _uploaded(file: dict) -> dt.datetime:
    return dt.datetime.fromisoformat(file["upload_time_iso_8601"].replace("Z", "+00:00"))


def _supports(file: dict, python: str) -> bool:
    requires = file.get("requires_python")
    return not requires or SpecifierSet(requires).contains(python)


def _release_ok(files: list[dict], cutoff: dt.datetime) -> bool:
    """Old enough and usable: its newest file is past the cooldown (a file added late restarts it), and
    each supported Python has a file whose requires_python allows it."""
    live = [f for f in files if not f.get("yanked")]
    if not live or max(_uploaded(f) for f in live) > cutoff:
        return False
    return all(any(_supports(f, python) for f in live) for python in PYTHONS)


def newest(name: str, current: str, cutoff: dt.datetime) -> tuple[str | None, str | None]:
    """The newest same-major release and the newest release overall, each only if newer than current."""
    response = requests.get(f"https://pypi.org/pypi/{name}/json", timeout=60)
    response.raise_for_status()
    releases = response.json()["releases"]
    now = Version(current)
    candidates = []
    for text, files in releases.items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if not version.is_prerelease and version > now and _release_ok(files, cutoff):
            candidates.append(version)
    same_major = [v for v in candidates if v.major == now.major]
    return (str(max(same_major)) if same_major else None, str(max(candidates)) if candidates else None)


def set_pin(text: str, name: str, old: str, new: str) -> str:
    """Rewrite one pin in pyproject.toml's text, in either ``name = "x"`` or inline-table form."""
    pattern = re.compile(rf'^({re.escape(name)}\s*=\s*(?:\{{[^}}\n]*?version\s*=\s*)?)"{re.escape(old)}"', re.M | re.I)
    updated, count = pattern.subn(rf'\g<1>"{new}"', text)
    if count != 1:
        raise SystemExit(f"{name}: expected one pin to rewrite, found {count}")
    return updated


def locked_versions(lock_text: str) -> dict[str, str]:
    lock = tomllib.loads(lock_text)
    return {package["name"]: package["version"] for package in lock.get("package", [])}


def bump(args: argparse.Namespace) -> None:
    pyproject_path = Path(args.pyproject)
    text = pyproject_path.read_text(encoding="utf-8")
    cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(days=args.cooldown_days)
    raised, majors = [], []
    for name, current in sorted(pinned_versions(tomllib.loads(text)).items()):
        if is_gpu_ml(name):
            continue
        minor_or_patch, latest = newest(name, current, cutoff)
        if minor_or_patch:
            text = set_pin(text, name, current, minor_or_patch)
            raised.append((name, current, minor_or_patch))
        if latest and Version(latest).major > Version(current).major:
            majors.append((name, current, latest))
    pyproject_path.write_text(text, encoding="utf-8")
    names = sorted(n for n in locked_versions(Path(args.lock).read_text(encoding="utf-8")) if not is_gpu_ml(n))
    Path(args.names).write_text("\n".join(names) + "\n", encoding="utf-8")
    Path(args.summary).write_text(_summary(raised, majors, args.cooldown_days), encoding="utf-8")
    print(f"raised {len(raised)} pins, {len(majors)} newer majors left alone, {len(names)} locked names to update")


def _summary(raised: list, majors: list, cooldown_days: int) -> str:
    lines = [
        "Weekly update of poetry.lock for everything outside the GPU/ML stack, in one poetry resolution.",
        "It's never merged automatically. It merges like any other pull request, on a full CI pass",
        "with review threads clean and a maintainer's OK.",
        f"Releases newer than {cooldown_days} days are left for next week. The GPU/ML stack waits for a hardware check.",
        "",
        "## Raised pins (minor and patch)",
        "",
    ]
    lines += [f"- {n} {a} to {b}" for n, a, b in raised] or ["- none, only packages locked without a pin moved"]
    lines += ["", "## Newer majors, not applied", ""]
    lines += [f"- {n} {a}, {b} is out" for n, a, b in majors] or ["- none"]
    return "\n".join(lines) + "\n"


def check(args: argparse.Namespace) -> None:
    before = locked_versions(Path(args.before).read_text(encoding="utf-8"))
    after = locked_versions(Path(args.after).read_text(encoding="utf-8"))
    moved = sorted(n for n in set(before) | set(after) if is_gpu_ml(n) and before.get(n) != after.get(n))
    if moved:
        changes = ", ".join(f"{n} {before.get(n)} to {after.get(n)}" for n in moved)
        sys.exit(f"GPU/ML packages changed, which this update must not do: {changes}")
    print("GPU/ML stack unchanged")
    audio = sorted(n for n in set(before) | set(after) if _matches(n, AUDIO_PATH) and before.get(n) != after.get(n))
    if audio and args.summary:
        lines = ["", "## Audio path changes", "", "Decide whether these need an A380 smoke before merging.", ""]
        lines += [f"- {n} {before.get(n, 'new')} to {after.get(n, 'removed')}" for n in audio]
        with open(args.summary, "a", encoding="utf-8") as summary:
            summary.write("\n".join(lines) + "\n")
    print(f"audio path changes: {', '.join(audio) or 'none'}")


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
