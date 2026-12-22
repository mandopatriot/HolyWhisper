"""A film whose folder fails while it's read: how that shows, and what the client is told."""

import errno
import os
from typing import Callable, TypeVar

from modules.core import process_exec

_Result = TypeVar("_Result")

#: The read errors of a folder or disk that fails. While reading damaged and cut-off films ffmpeg gave none of them, in any format tried.
_FOLDER_ERRORS = "EIO ESTALE ETIMEDOUT ENOTCONN EHOSTDOWN EHOSTUNREACH ENETUNREACH ENETDOWN ECONNRESET ECONNABORTED EACCES ENODEV"


class SourceReadError(RuntimeError):
    """The film's folder gave a read error on the way, so the converted sound stops too early."""

    #: What the client is told, and the status.
    ANSWER = ("The film couldn't be read to its end: its folder gave a read error", 503)


def stop_on_read_error(line: str):
    """End the conversion when ffmpeg can't read on: it would take that for the end of the film and exit with 0."""
    reason = line.partition("Error during demuxing: ")[2].strip()
    if reason and reason in [os.strerror(getattr(errno, name)) for name in _FOLDER_ERRORS.split()]:
        raise SourceReadError(f"The film couldn't be read to its end ({reason})")


def look(run: Callable[[], _Result], source_path: str) -> _Result:
    """``run()``, a command that looks at the film before the conversion. When it fails, the folder may be the reason.

    Its words don't tell: an mp4 whose index can't be read gives "Invalid data" like a cut-off one, and an mkv cut off
    in its first bytes gives "Input/output error" like a folder. So the folder is asked, and if it answers, the command
    runs once more. A film that is broken itself fails again.
    """
    try:
        return run()
    except (process_exec.CommandExecutionError, SourceReadError):
        _ask_folder(source_path)
        return run()


def _ask_folder(source_path: str):
    """Read the film's first bytes. A film nobody may read isn't a folder that fails."""
    try:
        with open(source_path, "rb") as film:
            film.read(1)
    except PermissionError:
        pass
    except OSError as exc:
        if errno.errorcode.get(exc.errno or 0) in _FOLDER_ERRORS.split():
            raise SourceReadError(f"The film couldn't be read to its end ({exc.strerror})") from exc
