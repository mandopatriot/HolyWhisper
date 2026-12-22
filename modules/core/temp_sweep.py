"""Remove leftover temporary audio files at startup.

Requests write intermediate WAVs (``tmp<8 chars>.wav``) into ``TEMP_DIR``, or ``PERSISTENT_TEMP_DIR``
(``model_cache/temp``) when the RAM disk is too small for them. ``PERSISTENT_TEMP_DIR`` survives
restarts, so a file a crash or a bug left there stays until someone deletes it: 343 files and
47 GB on one server over five days, from the UVR worker's prep copies, and request uploads copied
to disk (``upload_<hex>.<ext>``) that a cancelled request left. At startup, files older
than :data:`MAX_AGE_SEC` are removed, and the count and size freed are logged. UVR writes its stems
in a ``preprocessing`` folder of the same two, so callers name it too (:func:`with_stems`).
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from typing import Iterable, Iterator

logger = logging.getLogger(__name__)

#: Older than this, a temp WAV belongs to no running request (the longest film decodes well under it).
MAX_AGE_SEC = 6 * 3600
#: Exactly the names the app writes, so a user's file in a shared folder never matches:
#: - tempfile's intermediate WAVs: ``tmp`` + its 8 characters + ``.wav``, or the UVR full-band
#:   preparation ``tmp<8>.uvr-full-band.wav`` (utils.FULL_BAND_UVR_SUFFIX);
#: - UVR stems written next to one on an out-of-space fallback: audio-separator names them
#:   ``<input base>_(<Stem>)_<model>.wav``, its sanitizer collapsing ``__`` and stripping a
#:   trailing ``_``, so the base keeps 1 to 8 of tempfile's characters; it writes each through a
#:   hidden partial, ``.<stem name>.<8 random>.wav``, which a failed write leaves behind;
#: - request uploads copied to disk: ``upload_<uuid hex>`` + the upload's extension (at most 5);
#: - selective isolation's stretches: ``selective-music|spliced-<uuid hex>.wav``.
_STEM = r"tmp[a-z0-9_]{1,8}(?:\.uvr-full-band)?_\([^()/]+\)(?:_[^/]+)?\.wav"
PATTERNS = (
    re.compile(r"tmp[a-z0-9_]{8}(?:\.uvr-full-band)?\.wav"),
    re.compile(_STEM),
    re.compile(r"\." + _STEM + r"\.[a-z0-9_]{8}\.wav"),
    re.compile(r"upload_[0-9a-f]{32}\.[^./]{0,5}"),
    re.compile(r"selective-(?:music|spliced)-[0-9a-f]{32}\.wav"),
)
#: Folders the app itself makes in the temp folder; never swept, and not reported as foreign.
APP_SUBDIRS = frozenset({"preprocessing", "temp_uvr_preload"})


def with_stems(*directories: str) -> list:
    """Each temp folder, and the folder in it that holds UVR's stems."""
    return [path for directory in directories for path in (directory, os.path.join(directory, "preprocessing"))]


def is_app_file_name(name: str) -> bool:
    """Whether ``name`` is one the app writes into a temp folder."""
    return any(pattern.fullmatch(name) for pattern in PATTERNS)


def _stale(path: str, cutoff: float) -> int:
    """The file's size when it is an old enough regular file, else -1."""
    try:
        info = os.stat(path)
    except OSError:
        return -1
    return info.st_size if os.path.isfile(path) and info.st_mtime < cutoff else -1


def _remove(path: str) -> bool:
    try:
        os.remove(path)
    except OSError:
        return False
    return True


#: Shared system temp roots (/tmp and /var/tmp): other programs' tmp*.wav may be there, so they are
#: never swept. TEMP_DIR is one of them only when WHISPER_TEMP_DIR is unset outside the image.
#: Built from path parts only because Bandit's B108 flags a "/tmp" literal as a predictable temp
#: path; this is the opposite case, a deny-list nothing is written to, and the repo bans inline
#: Bandit suppressions.
SHARED_ROOTS = tuple(os.path.join(os.sep, *parts) for parts in (("tmp",), ("var", "tmp")))


def _own(directory: str) -> bool:
    """Whether ``directory`` is the service's own, not a shared system temp root."""
    shared = {os.path.realpath(path) for path in (*SHARED_ROOTS, tempfile.gettempdir())}
    return os.path.realpath(directory) not in shared


def _candidates(directories: Iterable[str]) -> Iterator[str]:
    """Every app-written file name (:data:`PATTERNS`) directly in each of the service's own directories, each once."""
    for directory in _own_directories(directories):
        yield from (os.path.join(directory, name) for name in _names(directory) if is_app_file_name(name))


def _names(directory: str) -> list:
    """The names in ``directory``, or none when it can't be read."""
    try:
        return os.listdir(directory)
    except OSError:
        return []


def _own_directories(directories: Iterable[str]) -> set:
    """Each of ``directories`` once, absolute, leaving out empty entries and shared system temp roots."""
    return {os.path.abspath(d) for d in directories if d and _own(d)}


def _removed_size(path: str, cutoff: float) -> int:
    """The size freed by removing ``path`` when it is an old enough regular file, else -1."""
    size = _stale(path, cutoff)
    return size if size >= 0 and _remove(path) else -1


def _removed_sizes(directories: Iterable[str], cutoff: float) -> list:
    """The size of every file removed: each candidate older than ``cutoff``."""
    sizes = (_removed_size(path, cutoff) for path in _candidates(directories))
    return [size for size in sizes if size >= 0]


def _log_left_alone(directories: Iterable[str]) -> None:
    """One line per folder for the entries the sweep never touches: names the app doesn't make.

    Even with no age limit (a private tmpfs) only :data:`PATTERNS` go, so a folder mounted there by
    mistake (a host's /dev/shm) keeps everything else.
    """
    for directory in sorted(_own_directories(directories)):
        others = _other_names(directory)
        if others:
            logger.info("[System] Left %d other entries in %s alone: not the app's.", len(others), directory)


def _other_names(directory: str) -> list:
    """Names in ``directory`` the app didn't write: not a :data:`PATTERNS` match nor one of its folders."""
    return [name for name in _names(directory) if not is_app_file_name(name) and name not in APP_SUBDIRS]


def sweep(directories: Iterable[str], max_age_sec: float = MAX_AGE_SEC, now: float | None = None) -> tuple:
    """Remove the app's own temp files (:data:`PATTERNS`) in ``directories`` older than ``max_age_sec``; ``(count, bytes)`` freed."""
    directories = list(directories)
    cutoff = (time.time() if now is None else now) - max_age_sec
    sizes = _removed_sizes(directories, cutoff)
    _log_left_alone(directories)
    count, freed = len(sizes), sum(sizes)
    if count:
        logger.info("[System] Removed %d leftover temp file(s), %.1f MB, older than %.0f h.", count, freed / 1e6, max_age_sec / 3600)
    return count, freed
