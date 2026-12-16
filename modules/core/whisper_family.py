"""Which Whisper the configured weights are: large-v3-turbo or not.

Turbo is large-v3 with its decoder cut to 4 layers (large-v3 has 32) and fine-tuned on
transcription only. Two things follow from that, and both ask this module: on an Intel GPU it
runs English at a higher window token cap (intel_tokens), and it cannot translate (asked to,
it returns the source language), so a translate request is refused rather than answered in the
wrong language (translation_guard).
"""

from __future__ import annotations

import functools
import importlib
import json
import os

#: Turbo's shape: large-v3's 32-layer encoder with a 4-layer decoder. Both are checked, since tiny
#: also has a 4-layer decoder (on a 4-layer encoder) and distilled checkpoints have 2.
TURBO_DECODER_LAYERS = 4
TURBO_ENCODER_LAYERS = 32


@functools.lru_cache(maxsize=16)
def is_turbo(model: str) -> bool:
    """Whether ``model`` (a directory or a hub id) is large-v3-turbo.

    The decoder depth in its config.json answers when it states one. A CTranslate2 conversion
    often does not, and before provisioning there is no file yet, so then the name does: the
    last path component or hub id containing "turbo".
    """
    if not str(model or "").strip():
        return False
    layers = _layers(model)
    if layers is not None:
        return layers == (TURBO_ENCODER_LAYERS, TURBO_DECODER_LAYERS)
    return "turbo" in os.path.basename(os.path.normpath(str(model or ""))).lower()


def _layers(model: str) -> tuple[int, int] | None:
    """``(encoder_layers, decoder_layers)`` from config.json, or None when it doesn't state both."""
    try:
        with open(os.path.join(str(model), "config.json"), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    layers = (data.get("encoder_layers"), data.get("decoder_layers")) if isinstance(data, dict) else (None, None)
    return layers if all(isinstance(value, int) for value in layers) else None


def turbo_model_in_use() -> str | None:
    """The first Whisper weights this deployment loads that are turbo (two engines on a hybrid host), or None.

    The NeMo engines count too: their Whisper companion loads ASR_MODEL, and it answers every
    language the NeMo model doesn't.
    """
    config = importlib.import_module("modules.core.config")
    models = (str(config.model_id_for_engine(engine) or "") for engine in config.engines_in_use())
    return next((model for model in models if is_turbo(model)), None)
