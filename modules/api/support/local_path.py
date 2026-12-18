"""Helpers for validating and logging approved local media paths."""

import logging
import os
import tempfile
from typing import Optional

from modules.core import config, utils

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
    """Return the canonical roots a caller-supplied path (``local_path``, ``video_file``) may name.

    These are the operator's media roots only: ``WHISPER_APPROVED_ROOTS`` and the bind mounts
    auto-approved at startup. The service's own directories are never among them, see
    :func:`is_path_approved`. Uploads the service materializes itself, which can sit under
    ``TEMP_DIR`` or ``PERSISTENT_TEMP_DIR``, don't come through here: they're trusted as
    ``MaterializedUploadPath`` in ``_trust_server_materialized_upload``.
    """
    return [os.path.realpath(root) for root in config.APPROVED_ROOTS]


def is_path_approved(normalized_path: str, approved_roots: list[str]) -> bool:
    """Return True when the (realpath-normalized) path is under an approved root and outside
    every one of the service's own directories, whatever the roots contain."""

    def _within(root: str) -> bool:
        return normalized_path == root or normalized_path.startswith(os.path.join(root, ""))

    if any(_within(own) for own in _app_owned_dirs()):
        return False
    return any(_within(root) for root in approved_roots)


def log_local_path_optimization(logger: logging.Logger, normalized_path: str):
    """Emit optimization log once per request for the resolved local path."""

    already_logged = getattr(utils.THREAD_CONTEXT, "optimized_local_path_logged", None)
    if already_logged != normalized_path:
        # The path stays at DEBUG: INFO+ lines become Sentry breadcrumbs when SENTRY_DSN is set.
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
