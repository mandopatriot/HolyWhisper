"""The two models of SUNG_LINES, fetched on first use and kept loaded.

The sound tagger's weights (``sound_tagger``) and the voice model's session
(``voice_embedder``) are small (21 MB and 26 MB on disk), so both stay in memory once a
request has needed them, until the engines are unloaded. The files are pinned by sha256 in
``model_provisioning``; a server configured to use them at startup has them already.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from modules.core import config, model_provisioning
from modules.inference.pipeline import sound_tagger, voice_embedder

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_LOADED: dict = {}


def tagger_weights() -> dict:
    """The sound tagger's arrays, loading (and downloading) them on first use."""
    return _loaded("tagger", model_provisioning.SUNG_TAGGER, sound_tagger.load_weights)


def voice_session() -> Any:
    """The voice model's ONNX Runtime session, opened (and downloaded) on first use."""
    return _loaded("voice", model_provisioning.SUNG_VOICE, voice_embedder.open_session)


def unload() -> None:
    """Drop both models; the next request that needs them loads them again."""
    with _LOCK:
        _LOADED.clear()


def _loaded(key: str, asset: tuple, load: Any) -> Any:
    with _LOCK:
        if key not in _LOADED:
            target_dir = model_provisioning.sung_model_dir(config)
            if not model_provisioning.ensure_pinned_file(target_dir, asset):
                raise RuntimeError(f"sung-lines model {asset[0]} could not be provisioned")
            logger.info("[Sung] Loading %s", asset[0])
            _LOADED[key] = load(os.path.join(target_dir, asset[0]))
        return _LOADED[key]
