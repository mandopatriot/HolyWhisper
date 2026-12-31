"""Shared monitoring I/O helpers."""

import contextlib
import errno
import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


#: The files whose trouble is in the log already. The dashboard asks every two seconds.
_TOLD: set[str] = set()
#: What a share answers that can't be asked to write its bytes out. The file is good, so it's saved all the same.
_NO_FSYNC = (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS)


def load_json_list_file(path: str) -> Optional[list[Any]]:
    """Load a JSON list from disk, returning None when missing or invalid. A broken byte costs its own character only.

    Raises OSError if the disk doesn't give the file: it may well be a good one, so nothing may be written over it.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            # Python writes a number that JSON has no form for, such as NaN, and reads it back. No browser does. A control
            # character in a text costs nothing either (strict=False).
            loaded = json.load(f, parse_constant=lambda _: None, strict=False)
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(loaded, list):
        return None
    _TOLD.discard(path)
    return loaded


def tell_once(path: str, error: OSError) -> None:
    """Log that a file can't be used now, and not again before it could be read in between."""
    if path not in _TOLD:
        _TOLD.add(path)
        logger.error("[Storage] %s can't be used now. It stays as it is: %s", path, error)


def write_json_file(path: str, data: Any) -> None:
    """Replace a JSON file in one step, once its bytes are on the disk. After a power cut it's the old one or the new one, never half."""
    tmp_file = f"{path}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        _write_out(f.fileno())
    os.replace(tmp_file, path)


def _write_out(number: int) -> None:
    """Have an open file's bytes put on the disk, where the disk can do that. A full or broken one still raises."""
    try:
        os.fsync(number)
    except OSError as error:
        if error.errno not in _NO_FSYNC:
            raise


def put_aside(path: str) -> None:
    """Rename a file whose content can't be used to ``.bad``, so that the next save doesn't write over it. Nothing happens without one.

    The first ``.bad`` stays, as it goes back the furthest. A later file becomes ``.bad2``.
    """
    aside = f"{path}.bad2" if os.path.exists(f"{path}.bad") else f"{path}.bad"
    with contextlib.suppress(FileNotFoundError):
        os.replace(path, aside)
        logger.error("[Storage] %s couldn't be read. It's kept as %s, and a new one begins.", path, os.path.basename(aside))


def was_here(path: str) -> bool:
    """Whether there is such a file, or was one that :func:`put_aside` took. Raises OSError if the disk doesn't say."""
    for name in (path, f"{path}.bad"):
        with contextlib.suppress(FileNotFoundError):
            os.stat(name)
            return True
    return False
