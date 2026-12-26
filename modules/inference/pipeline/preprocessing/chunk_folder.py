"""audio-separator's chunk folder, moved off the container's root filesystem.

Audio longer than ``UVR_CHUNK_DURATION`` is separated in pieces, and audio-separator keeps the pieces and
their stems in a folder it makes under the system temp root: about 2.5 GB for a two-hour film, left there
when the worker crashes. Its one call for that folder takes no setting, so it is answered here: the job's
own folder on persistent storage, which goes with the job (job_temp). What a killed worker left there goes when the
next one asks for its folder, so a long film never needs the room twice.

When that folder is full, another folder for the finished vocals doesn't help: the pieces go to the same one again.
"""

import contextlib
import errno
import gc
import os
import re
import shutil
import tempfile
import traceback
import types

from modules.core import config, job_temp

#: What audio-separator names the folder; every other caller's folder is made as asked.
PREFIX = "audio-separator-chunks-"
#: What a write to a full disk fails with, and one over a quota.
_FULL = (errno.ENOSPC, errno.EDQUOT)


def install() -> None:
    """Answer audio-separator's call for a chunk folder, once per process."""
    make = tempfile.mkdtemp
    if getattr(make, "answers_chunk_folders", False):
        return

    def mkdtemp(*args, **kwargs):
        if kwargs.get("prefix") == PREFIX and not kwargs.get("dir"):
            kwargs["dir"] = job_temp.task_dir(config.PERSISTENT_DIR)
            _remove_left_behind(kwargs["dir"])
        return make(*args, **kwargs)

    setattr(mkdtemp, "answers_chunk_folders", True)
    tempfile.mkdtemp = mkdtemp


def _remove_left_behind(job_dir: str | None) -> None:
    """Delete a killed worker's chunk folders. A job separates one sound at a time, so nobody uses them any more.

    Without a job it's the shared temp root, where such a folder can be anybody's.
    """
    if job_dir is None:
        return
    for name in os.listdir(job_dir):
        if name.startswith(PREFIX):
            shutil.rmtree(os.path.join(job_dir, name), ignore_errors=True)


def full_disk_code(error: BaseException) -> int | None:
    """The error number when the disk or the quota is full: the error's own, or of the one audio-separator wrapped in it."""
    codes = {getattr(err, "errno", None) for err in (error, error.__cause__)} - {None}
    if not codes:
        return _code_from_ffmpeg(error.__cause__ or error)
    return next(iter(codes.intersection(_FULL)), None)


def _code_from_ffmpeg(error: BaseException) -> int | None:
    """The same from a failed ffmpeg call, pydub's or our own, which gives no number, only what ffmpeg printed.

    ffmpeg writes it as "[out#0/wav @ 0x5dc2] Error writing trailer: No space left on device". A file's name or title with
    those words never stands like that: the reason comes last, and a title has no brackets before it.
    """
    printed = {"CouldntEncodeError": str(error), "CommandExecutionError": getattr(error, "stderr", "")}.get(type(error).__name__, "")
    line = r"^\[[^\]]+\] Error [^:]+: {}$"
    return next((code for code in _FULL if re.search(line.format(os.strerror(code)), printed, re.MULTILINE)), None)


def _temp_files(error: BaseException) -> set[str]:
    """pydub's own temp files, from the frames of its failed call. A temp file in another module's frame isn't touched.

    It writes a stem to the first, ffmpeg converts that into the second, and the second is copied to the stem's place.
    It deletes them only when all of this worked. Read without f_locals: Python 3.12 keeps that dict, and the open files in
    it, after the frame is cleared.
    """
    frames = [frame for frame, _line in traceback.walk_tb(error.__traceback__) if _is_pydubs(frame)]
    return {value.name for value in gc.get_referents(*frames) if type(value).__name__ == "_TemporaryFileWrapper"}


def _is_pydubs(frame: types.FrameType) -> bool:
    return frame.f_globals.get("__name__", "").split(".")[0] == "pydub"


def _full_temp_folder(error: Exception) -> str | None:
    """The folder of pydub's temp files, when writing one of those failed and not the copy to the stem's place."""
    cause = error.__cause__ or error
    temp_files = _temp_files(cause)
    copying = len(temp_files) == 2 and isinstance(cause, OSError)
    return None if copying or not temp_files else os.path.dirname(temp_files.pop())


def _full_folder(error: Exception, path: str | None) -> str:
    """The folder that was full. The split of the audio names no file, and goes to the pieces' folder."""
    named = _full_temp_folder(error) or os.path.dirname(path or "")
    return named or job_temp.task_dir(config.PERSISTENT_DIR) or tempfile.gettempdir()


def raise_unless_out_dir_is_full(error: Exception, out_dir: str) -> None:
    """Return only when ``out_dir``, the finished vocals' folder, was full, since the next one can be another disk.

    For any other full folder an OSError that names it is raised, and any other error is raised as it is.
    """
    code = full_disk_code(error)
    if code is None:
        raise error
    path = getattr(error, "path", None) or getattr(error, "filename", None)
    folder = _full_folder(error, path)
    if os.path.abspath(out_dir) not in (os.path.abspath(folder), os.path.abspath(path or folder)):
        raise OSError(code, os.strerror(code), folder) from error


def release_frames(error: BaseException | None) -> None:
    """Delete pydub's temp files and clear the frames of a failed separation: a file left open in them keeps its space."""
    while error is not None:
        for name in _temp_files(error):
            with contextlib.suppress(OSError):
                os.remove(name)
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__
