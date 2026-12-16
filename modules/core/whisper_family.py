"""Which Whisper the configured weights are: large-v3-turbo or not.

Turbo is large-v3 with its decoder cut to 4 layers (large-v3 has 32) and fine-tuned on
transcription only. Two things follow from that, and both ask this module: on an Intel GPU it
runs English at a higher window token cap (intel_tokens), and it cannot translate (asked to,
it returns the source language), so a translate request is refused rather than answered in the
wrong language (translation_guard).
"""

from __future__ import annotations

import functools
import json
import os

#: A decoder this shallow is turbo's.
TURBO_DECODER_LAYERS = 4


@functools.lru_cache(maxsize=16)
def is_turbo(model: str) -> bool:
    """Whether ``model`` (a directory or a hub id) is large-v3-turbo.

    The decoder depth in its config.json answers when it states one. A CTranslate2 conversion
    often does not, and before provisioning there is no file yet, so then the name does: the
    last path component or hub id containing "turbo".
    """
    layers = _decoder_layers(model)
    if layers is not None:
        return 0 < layers <= TURBO_DECODER_LAYERS
    return "turbo" in os.path.basename(os.path.normpath(str(model or ""))).lower()


def _decoder_layers(model: str) -> int | None:
    try:
        with open(os.path.join(str(model), "config.json"), encoding="utf-8") as handle:
            layers = json.load(handle).get("decoder_layers")
    except (OSError, ValueError, AttributeError):
        return None
    return layers if isinstance(layers, int) else None
