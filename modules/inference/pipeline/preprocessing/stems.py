"""Where UVR stems may be resolved, and how a skipped isolation is reported.

A stem's resolved path is tracked and deleted at request cleanup, so it may only ever be inside the
service's own output folders. A full-band WAV goes to separation unconverted, so the source can be
a client's file in a media folder, and a stem resolved next to it would delete a file there.
"""

import errno
import logging
import os

from modules.core import memory_errors, utils

from .chunk_folder import full_disk_code, release_frames
from .helpers import existing_stem_candidates, is_inside_any, progress_target

logger = logging.getLogger(__name__)

#: The dashboard's label for the isolation of a film or of its stretches, unless a caller passes its own.
FILM_STAGE = "Vocal Separation"
#: How the reason for a full disk begins. A worker process passes only that text on, not the error.
_DISK_FULL = "the disk is full: "
#: Two more reasons with a word of their own for clients (see client_note).
CONVERSION_FAILED = "converting the audio for separation failed"
NO_SEPARATOR = "the unit has no separator"
#: How a reason begins, and the word a client gets for it. The reason itself can name a folder, so only the word goes out.
_CLIENT_WORDS = {_DISK_FULL: "disk_full", CONVERSION_FAILED: "conversion_failed", NO_SEPARATOR: "no_separator"}


class StemOutsideServiceFoldersError(RuntimeError):
    """A UVR stem resolved outside the service's own output folders. It's neither used nor deleted."""


def resolve_stem_path(path_value, candidate_dirs: list[str], cache_dir: str) -> str:
    """The stem's absolute path inside the candidate dirs or the cache, else StemOutsideServiceFoldersError."""
    found = next(existing_stem_candidates(path_value, candidate_dirs), None)
    resolved = path_value if os.path.isabs(path_value) else found or os.path.join(cache_dir, path_value)
    if not is_inside_any(resolved, [*candidate_dirs, cache_dir]):
        raise StemOutsideServiceFoldersError("UVR stem resolved outside the service's output folders; not using or deleting it")
    return resolved


def note_isolation_skipped(audio_path, reason: str) -> None:
    """Log why isolation was skipped and keep the reason for the request's task (see take_isolation_skip)."""
    # Basename only, so the WARNING line names no directory.
    logger.warning("[UVR] Isolation skipped for %s: %s. Using the unseparated audio.", os.path.basename(str(audio_path)), reason)
    utils.THREAD_CONTEXT.isolation_skip_reason = reason


def take_isolation_skip() -> str | None:
    """The reason isolation was skipped on this thread since the last call, if it was, and clear it."""
    reason = getattr(utils.THREAD_CONTEXT, "isolation_skip_reason", None)
    utils.THREAD_CONTEXT.isolation_skip_reason = None
    utils.THREAD_CONTEXT.isolation_disk_full = (reason or "").startswith(_DISK_FULL)
    utils.THREAD_CONTEXT.isolation_client_word = _client_word(reason) if reason else None
    return reason


class SeparationDiskFullError(OSError):
    """The disk was full in the separation itself, and the job has that reason already (resumable_decode)."""


def _client_word(reason: str) -> str:
    return next((word for start, word in _CLIENT_WORDS.items() if reason.startswith(start)), "separation_failed")


def note_disk_full_for_client() -> None:
    """The disk filled up next to a separation that went well (selective isolation's cut or splice)."""
    utils.THREAD_CONTEXT.isolation_client_word = _CLIENT_WORDS[_DISK_FULL]


def forget_client_note() -> None:
    """Before a request's isolation: an earlier one, such as language detection's, says nothing about it."""
    utils.THREAD_CONTEXT.isolation_client_word = None


def client_note() -> dict[str, str]:
    """``isolation_skipped`` for the JSON answer and /status when the last isolation was skipped or failed, else nothing."""
    word = getattr(utils.THREAD_CONTEXT, "isolation_client_word", None)
    return {"isolation_skipped": word} if word else {}


def input_given_back() -> Exception:
    """The error for a separation that just gave its input back on this thread: a full disk, or another failure."""
    if getattr(utils.THREAD_CONTEXT, "isolation_disk_full", False):
        return SeparationDiskFullError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    return RuntimeError("UVR returned its input")


def skip_if_stem_refused(error: BaseException, audio_path) -> bool:
    """For a refused stem: note the skipped isolation (no CPU retry, it isn't a device fault) and return True."""
    if not isinstance(error, StemOutsideServiceFoldersError):
        return False
    note_isolation_skipped(audio_path, "a stem resolved outside the service's folders")
    return True


def skip_if_disk_is_full(error: BaseException) -> bool:
    """For a full disk: keep the reason, which names the folder, and return True. No CPU retry, it would fill the disk again.

    The request logs the reason once (resumable_decode).
    """
    if full_disk_code(error) is None:
        return False
    utils.THREAD_CONTEXT.isolation_skip_reason = f"{_DISK_FULL}{error}"
    release_frames(error)
    return True


def card_failed(unit: dict | None, device_id: str, error: BaseException) -> str:
    """What went wrong on the unit's card, in a few words for the job. The log has the error itself."""
    what = "ran out of memory" if memory_errors.is_out_of_memory(error) else f"failed ({type(error).__name__})"
    return f"{unit['name'] if unit else device_id} {what}"


def tell_cpu_fallback(why: str, stage: str) -> None:
    """The isolation runs on the processor after its card failed, and a film can take hours there. The job is told at once.

    /history has it as ``isolation: cpu``, and the dashboard's row shows it while the job runs. Language detection's
    short clip has a stage of its own and says nothing about the film.
    """
    if stage != FILM_STAGE:
        return
    progress_target().update_task_metadata(isolation="cpu", isolation_cpu_reason=why)


def clear_cpu_fallback(stage: str) -> None:
    """The separation starts again, and may get its card this time: only the try that finishes says where the voice came from."""
    if stage == FILM_STAGE:
        progress_target().update_task_metadata(isolation=None, isolation_cpu_reason=None)


def give_up(audio_path, error, message: str) -> None:
    """A failed separation: logged with its traceback first, the job told it runs unseparated, then its frames released."""
    logger.error("%s: %s", message, error, exc_info=error)
    note_isolation_skipped(audio_path, f"separation failed ({type(error).__name__})")
    release_frames(error)
