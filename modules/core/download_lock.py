"""One download of a model at a time, also between containers that share the model folder.

A start deletes an unfinished model and downloads it again. Without a lock, a second container took the first one's
running download for such a leftover. huggingface_hub's own locks don't prevent that: each covers one file, and whoever
gets it next deletes that file and downloads it again.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows has no flock: there each model folder serves one instance
    fcntl = None

logger = logging.getLogger(__name__)

POLL_SEC = 2.0
#: A direct download goes into a file of this name beside the model first.
PART_PREFIX = "model_dl_"
#: A lock is passed over when its download has written nothing for this long: a share can keep one whose machine is gone, and an
#: SMB share that refuses every lock looks the same. There, each model that has to be downloaded starts this much later.
#: huggingface_hub and its Xet client give a dead connection up after a few minutes, so a download that lives writes sooner.
STALL_SEC = 900.0


#: The models whose lock this thread holds.
_HELD = threading.local()


@contextlib.contextmanager
def held(target: str | Path) -> Iterator[None]:
    """Hold the lock on ``target``, a model's file or folder, after waiting for whoever has it.

    Where locks don't work the download runs without one. A thread that holds it already goes on, or it would wait for itself:
    a start's download of the isolation model runs through audio-separator, whose own download takes the lock for a job.
    """
    path = Path(target)
    mine: set[Path] = _HELD.__dict__.setdefault("paths", set())
    if path in mine:
        yield
        return
    descriptor = _open(path)
    mine.add(path)
    try:
        if descriptor is not None:
            _wait(descriptor, path)
        yield
    finally:
        mine.discard(path)
        if descriptor is not None:
            os.close(descriptor)


def _open(path: Path) -> int | None:
    """The lock file, beside the model because an unfinished model's folder gets deleted. It stays there, empty."""
    if fcntl is None:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return _opened(path.with_name(f".{path.name}.lock"))
    except OSError as exc:
        logger.debug("[Integrity] No lock file for %s: %s", path, exc)
        return None


def _opened(file: Path) -> int:
    """Its descriptor. A link in its place is refused, or the file would be made wherever that points.

    A container that runs as somebody else may only read the file, which is enough for a lock on a disk. A network share
    can want a file open for writing, and then the download runs without the lock.
    """
    try:
        return os.open(file, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
    except PermissionError:
        return os.open(file, os.O_RDONLY | os.O_NOFOLLOW)


def _wait(descriptor: int, path: Path) -> None:
    """Return with the lock, or without it once nothing moves any more in the model folder."""
    seen, moved = None, time.monotonic()
    while not _is_free(descriptor):
        if seen is None:
            logger.info("[Integrity] %s is being downloaded by another container or worker. Waiting for it.", path)
        before, seen = seen, _written(path)
        moved = moved if seen == before else time.monotonic()
        if time.monotonic() - moved >= STALL_SEC:
            logger.warning("[Integrity] Nothing was written for %s in %.0f s, so it's downloaded here.", path, STALL_SEC)
            return
        time.sleep(POLL_SEC)


def _is_free(descriptor: int) -> bool:
    """Take the lock if nobody has it. True also where locks don't work, as nobody can be waited for there."""
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):  # Linux answers EACCES for a lock somebody has on an SMB share
        return False
    except OSError as exc:
        logger.warning("[Integrity] No file locks in the model folder (%s). Only one container at a time should download into it.", exc)
    return True


def _written(path: Path) -> set:
    """What the download has written so far: each file with its size and time. Empty when one went away meanwhile.

    A model of one file is that file and those a direct download fills first. The folder around it holds other models too,
    and whatever is written there would keep a stale lock alive.
    """
    try:
        files = path.rglob("*") if path.is_dir() else filter(Path.exists, [path, *path.parent.glob(f"{PART_PREFIX}*")])
        return {(file, file.stat().st_size, file.stat().st_mtime_ns) for file in files}
    except OSError:
        return set()
