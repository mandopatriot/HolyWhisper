"""Helpers for validating and logging approved local media paths."""

import asyncio
import collections
import contextvars
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from typing import Callable, Optional

from modules.core import config, utils, utils_helpers

_MEDIA_PATH_EXTENSIONS = (
    ".mkv",
    ".mp4",
    ".avi",
    ".wav",
    ".m4a",
    ".mp3",
    ".flac",
    ".ts",
    ".mov",
    ".webm",
    ".wmv",
    ".mpg",
    ".mpeg",
)

#: A folder gets this long to answer. A disk that slept needs a part of it.
_PATIENCE_SEC = 30.0
#: As many links as the system itself follows.
_MOST_LINKS = 40

#: One thread for each approved folder, and one for the paths in none. So a folder that hangs holds one, however many ask for it.
_THREADS: dict[str, ThreadPoolExecutor] = collections.defaultdict(lambda: ThreadPoolExecutor(1, "folder-check"))


#: Where each approved folder led when it was asked last.
_LED_TO: dict[str, str] = {}


class FolderNotAnsweringError(utils_helpers.SourceReadError):
    """The film's folder hangs: reading it gives neither an answer nor an error."""

    ANSWER = ("The film's folder doesn't answer", 503)


def approved_folder(path: str) -> str:
    """The approved folder a path is in by its name alone, or "". No folder is asked, so one that hangs can't hold this up."""
    plain = os.path.normpath(path.strip().strip('"').strip("'"))
    return max((root for root in config.APPROVED_ROOTS if f"{plain}/".startswith(os.path.join(root, ""))), key=len, default="")


class Way:
    """The way to a film, for a caller that wants to know which folder is being asked."""

    def goes_to(self, place: str) -> None:
        """The next step asks the folder of ``place``."""

    def run(self, step: Callable, *args):
        """``step`` on the folder's thread."""
        return step(*args)


async def ask_folder(resolve: Callable[[str], Optional[str]], path: str, upload, way: Optional[Way] = None) -> Optional[str]:
    """``resolve`` for where the path's links lead, in that folder's own thread. Without an answer after ``_PATIENCE_SEC`` the
    ``upload`` has to do, if there is one.

    A healthy folder can hold a link into one that hangs, so the path is followed link by link first, each step in the
    thread of the folder it asks. Otherwise the healthy folder's thread would hang, and with it every other film in there.
    """
    try:
        return await asyncio.wait_for(_ask(resolve, path, way or Way()), _PATIENCE_SEC)
    except TimeoutError as exc:
        if not upload:
            raise FolderNotAnsweringError("The film's folder doesn't answer") from exc
        logging.getLogger(__name__).warning("[System] The film's folder doesn't answer, so the upload is used.")
        return None


async def _ask(resolve: Callable[[str], Optional[str]], path: str, way: Way) -> Optional[str]:
    place = await _end_of_links(path, way)
    return await _in_folder(place, way, resolve, place)


def _in_folder(place: str, way: Way, step: Callable, *args) -> asyncio.Future:
    way.goes_to(place)
    return asyncio.wrap_future(_THREADS[approved_folder(place)].submit(contextvars.copy_context().run, way.run, step, *args))


async def _end_of_links(path: str, way: Way) -> str:
    """Where the path's links lead. A plus sign may stand for a space, as in resolve_local_path."""
    plain = path.strip().strip('"').strip("'")
    place = plain
    for place in dict.fromkeys((plain, plain.replace("+", " "))):
        for _ in range(_MOST_LINKS):
            ahead = await _in_folder(place, way, _past_first_link, place)
            if ahead in (None, place):
                break
            place = ahead
        if ahead:
            break
    return place


def _past_first_link(path: str) -> Optional[str]:
    """``path`` with its first link replaced by where that leads, ``path`` itself when it has none, or None when nothing is there.

    An approved folder that is a link itself counts as a plain one, as the path's own name tells whose thread it is.
    """
    folder, place, parts = f"{approved_folder(path).rstrip('/')}/", "/", PurePosixPath(path).parts
    for done, part in enumerate(parts, 1):
        place = os.path.normpath(os.path.join(place, part))
        if not folder.startswith(f"{place}/") and os.path.islink(place):
            return os.path.join(os.path.dirname(place), os.readlink(place), *parts[done:])
    return path if os.path.lexists(place) else None


def _app_owned_dirs() -> list[str]:
    """The service's own directories, which a caller-supplied path may never name.

    History, settings, keys, logs, models and other requests' uploads live here, and so does
    the code (the working directory). ``TEMP_DIR`` defaults to ``<system temp>/whisper``, never
    the bare system temp, so refusing it doesn't catch unrelated paths under /tmp.
    """
    system_temp = os.path.realpath(tempfile.gettempdir())
    dirs = [
        config.PERSISTENT_DIR,
        config.PERSISTENT_TEMP_DIR,
        config.TEMP_DIR,
        config.OV_CACHE_DIR,
        getattr(config, "STATE_DIR", None),
        getattr(config, "LOG_DIR", None),
        getattr(config, "PREPROCESSING_CACHE_DIR", None),
        getattr(config, "PERSISTENT_FALLBACK", None),
        os.path.dirname(getattr(config, "OV_MODEL_BAKED", "")),  # the models baked into the image, /app/system_models
        getattr(config, "OV_MODEL_LEGACY", None),  # the legacy /models/whisper-openvino mount
        os.getcwd(),
        os.path.join(system_temp, "whisper"),  # the image's default WHISPER_TEMP_DIR, /tmp/whisper
        os.path.join(system_temp, "whisper-runtime"),
        os.path.join(system_temp, "preprocessing"),  # the preprocessing cache's fallback
    ]
    return sorted({os.path.realpath(d) for d in dirs if d})


def get_approved_roots() -> list[str]:
    """Return the roots, as they are configured, that a caller-supplied path (``local_path``, ``video_file``) may name.

    These are the operator's media roots only: ``WHISPER_APPROVED_ROOTS`` and the bind mounts
    auto-approved at startup. The service's own directories are never among them, see
    :func:`is_path_approved`. Uploads the service materializes itself, which can sit under
    ``TEMP_DIR`` or ``PERSISTENT_TEMP_DIR``, don't come through here: they're trusted as
    ``MaterializedUploadPath`` in ``_trust_server_materialized_upload``.
    """
    return list(config.APPROVED_ROOTS)


def is_path_approved(normalized_path: str, approved_roots: list[str], own_root: str = "") -> bool:
    """Return True when the (realpath-normalized) path is under an approved root and outside
    every one of the service's own directories, whatever the roots contain.

    A real path has no links in it, so one that begins with a root's plain name is under that root. The roots
    are resolved only when no name fits, as that asks each folder, and one that hangs would hold up the others' films.
    A root that is a link is asked before those: ``own_root``, the one the path was in by its name, and one that led there last time.
    """

    def _within(root: str) -> bool:
        return normalized_path == root or normalized_path.startswith(os.path.join(root, ""))

    if any(map(_within, _app_owned_dirs())):
        return False

    def _asked_later(root: str) -> bool:
        return root != own_root and not _within(_LED_TO.get(root, root))

    roots = [root for root in approved_roots if root]
    return any(map(_within, roots)) or any(map(_within, map(_real_root, sorted(roots, key=_asked_later))))


def _real_root(root: str) -> str:
    """Always asked anew: where a link led last time only says which root to ask first."""
    _LED_TO[root] = os.path.realpath(root)
    return _LED_TO[root]


def log_local_path_optimization(logger: logging.Logger, normalized_path: str):
    """Emit optimization log once per request for the resolved local path."""

    already_logged = getattr(utils.THREAD_CONTEXT, "optimized_local_path_logged", None)
    if already_logged != normalized_path:
        # The path stays at DEBUG, out of the INFO log.
        logger.info("[System] Optimization: Using Local Path")
        logger.debug("[System] Local path: %s", normalized_path)
        utils.THREAD_CONTEXT.optimized_local_path_logged = normalized_path


def looks_like_media_path(value: str) -> bool:
    """Return True when a string looks like an absolute media file path."""
    clean = value.strip().strip('"').strip("'")
    if not clean.startswith("/"):
        return False
    lower = clean.lower()
    return any(lower.endswith(ext) for ext in _MEDIA_PATH_EXTENSIONS)


def extract_path_from_mapping_keys(data: dict) -> Optional[str]:
    """Recover Bazarr JSON bodies that encode the media path as the object key."""
    if not isinstance(data, dict):
        return None
    for key in data:
        if isinstance(key, str) and looks_like_media_path(key):
            return key.strip().strip('"').strip("'")
    return None


def _strip_media_path_keys(params: dict) -> dict:
    normalized = {}
    for key, value in params.items():
        if isinstance(key, str) and looks_like_media_path(key):
            continue
        normalized[key] = value
    return normalized


def normalize_bazarr_request_params(params: dict) -> dict:
    """Promote path-as-key Bazarr payloads to local_path and drop duplicate keys."""
    if not isinstance(params, dict):
        return {}
    path = extract_path_from_mapping_keys(params)
    normalized = _strip_media_path_keys(params)
    if path:
        normalized["local_path"] = path
    return normalized
