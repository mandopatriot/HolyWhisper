"""A film whose folder fails while it's read: how that shows, and what the client is told."""

import errno
import os
from typing import Callable, TypeVar

from modules.core import process_exec

_Result = TypeVar("_Result")

#: The read errors of a folder or disk that fails. While reading damaged and cut-off films ffmpeg gave none of them, in any format tried.
_FOLDER_ERRORS = "EIO ESTALE ETIMEDOUT ENOTCONN EHOSTDOWN EHOSTUNREACH ENETUNREACH ENETDOWN ECONNRESET ECONNABORTED EACCES ENODEV"

#: No film is shorter than this.
_HEAD_BYTES = 4096

#: How long the second look for the film's tracks may take, when the first one ran out of time.
SECOND_LOOK_SEC = 30.0


class SourceReadError(RuntimeError):
    """The film's folder gave a read error on the way, so the converted sound stops too early."""

    #: What the client is told, and the status.
    ANSWER = ("The film couldn't be read to its end: its folder gave a read error", 503)


class SlowReadError(SourceReadError):
    """The film gave neither an answer nor an error in time."""

    ANSWER = ("The film couldn't be read in time: its folder or this server is too slow right now", 503)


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


def look_patiently(run: Callable[[float], _Result], source_path: str, seconds: float) -> _Result:
    """``look`` for a command the subtitle can't be right without: ``run(seconds)`` may not run out of time and be left out.

    The folder may be a disk that wakes up, or a cloud drive. So the command runs once more, for ``SECOND_LOOK_SEC``. The
    folder isn't asked first, as opening the film in this process could hang without end.
    """
    try:
        return look(lambda: run(seconds), source_path)
    except process_exec.CommandTimeoutError:
        pass
    try:
        return look(lambda: run(SECOND_LOOK_SEC), source_path)
    except process_exec.CommandTimeoutError as exc:
        raise SlowReadError("The film couldn't be read in time") from exc


def _ask_folder(source_path: str, size: int = 1) -> int:
    """Read the film's first bytes, and say how many there are. A film nobody may read isn't a folder that fails."""
    try:
        with open(source_path, "rb") as film:
            return len(film.read(size))
    except PermissionError:
        return 0
    except OSError as exc:
        _stop_on(exc)
        return 0


def _stop_on(error: BaseException | None):
    """Raise SourceReadError when ``error`` is one a folder or disk that fails gives."""
    if errno.errorcode.get(getattr(error, "errno", None) or 0) in _FOLDER_ERRORS.split():
        raise SourceReadError(f"The film couldn't be read to its end ({getattr(error, 'strerror', '')})") from error


def stop_if_folder_fails(source_path: str):
    """Raise SourceReadError when looking for the film gives a read error. That isn't the same as no film."""
    try:
        os.stat(source_path)
    except PermissionError:
        pass
    except OSError as exc:
        _stop_on(exc)


def stop_if_folder_failed(words: str, source_path: str):
    """Raise SourceReadError when a command that couldn't read the film ended with a folder's error, and see stop_on_folder_error."""
    for name in _FOLDER_ERRORS.split():
        number = getattr(errno, name)
        if words.rstrip().endswith(os.strerror(number)):
            stop_on_folder_error(OSError(number, os.strerror(number)), source_path)


def stop_on_folder_error(error: BaseException | None, source_path: str):
    """The same for an ``error`` from reading the film. One cut off in its first bytes gives it too, so what is left of it is read."""
    if _ask_folder(source_path, _HEAD_BYTES) == _HEAD_BYTES:
        _stop_on(error)


def is_broken_film(error: BaseException) -> bool:
    """Whether an ``error`` from decoding the film, that isn't its folder's, comes from what the file holds.

    Broken data, an early end, or no sound track. FFmpeg calls some damage an operation that isn't permitted, and has no name
    for some. Everything else is the server's: no memory, no library, a film that's gone or that it isn't allowed to read.
    """
    if isinstance(error, (OSError, MemoryError)):
        return getattr(error, "errno", None) in (errno.EIO, errno.EPERM)
    return isinstance(error, (ValueError, EOFError, IndexError)) or type(error).__module__ == "av.error"
