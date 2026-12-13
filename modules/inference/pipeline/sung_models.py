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

#: Guards ``_LOADED`` only, and is never held across a download or a load, so unloading (which
#: the engine pool does under its own lock) never waits on the network.
_STATE_LOCK = threading.Lock()
#: One per model: two requests that need the same model fetch and load it once.
_LOAD_LOCKS = {"tagger": threading.Lock(), "voice": threading.Lock()}
_LOADED: dict = {}


def tagger_weights() -> dict:
    """The sound tagger's arrays, loading (and downloading) them on first use."""
    return _loaded("tagger", model_provisioning.SUNG_TAGGER, sound_tagger.load_weights)


def voice_session() -> Any:
    """The voice model's ONNX Runtime session, opened (and downloaded) on first use."""
    return _loaded("voice", model_provisioning.SUNG_VOICE, voice_embedder.open_session)


def unload() -> None:
    """Drop both models; the next request that needs them loads them again."""
    with _STATE_LOCK:
        _LOADED.clear()


def _loaded(key: str, asset: tuple, load: Any) -> Any:
    model = _get(key)
    if model is not None:
        return model
    with _LOAD_LOCKS[key]:
        return _get(key) or _fetch_and_load(key, asset, load)


def _get(key: str) -> Any:
    with _STATE_LOCK:
        return _LOADED.get(key)


def _fetch_and_load(key: str, asset: tuple, load: Any) -> Any:
    target_dir = model_provisioning.sung_model_dir(config)
    if not model_provisioning.ensure_pinned_file(target_dir, asset):
        raise RuntimeError(f"sung-lines model {asset[0]} could not be provisioned")
    logger.info("[Sung] Loading %s", asset[0])
    model = load(os.path.join(target_dir, asset[0]))
    with _STATE_LOCK:
        _LOADED[key] = model
    return model
