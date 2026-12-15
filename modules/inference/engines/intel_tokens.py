"""How many tokens INTEL-WHISPER may decode in one 30 s window (``max_new_tokens``), by language.

OpenVINO GenAI's long-form decoding gives every 30 s window its own generation, so the cap
applies per window. A window that loops can run to it and keep the memory it needed
(openvinotoolkit/openvino.genai#5263); one that stops short of it is unchanged. On CPU
(docs/TUNING.md) English film audio never used more than 150 content tokens in a window,
and 224 left every English transcript identical while cutting a looping clip's tokens,
time and memory. On the Arc A380, 224 slowed each of the 14 non-empty English windows
tested by 3-19%, with the same text on 19 of 20, so both default to 448 (no cap);
INTEL_MAX_NEW_TOKENS_EN=224 is opt-in. Dense speech in other scripts used up to 336.

The language is the request's, or the one detected before decoding. Auto-detection on
the engine's first chunk is decoded with INTEL_MAX_NEW_TOKENS, and the cap follows the
locked language from the next chunk on.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Optional

from modules.core import config_intel

logger = logging.getLogger(__name__)


def is_english(language: Optional[str]) -> bool:
    """Whether ``language`` ("en", "English", "<|en|>", or with a region: "en-US", "en_GB") names English."""
    name = str(language or "").strip().strip("<|>").lower().replace("_", "-")
    return name.split("-", 1)[0] in ("en", "english")


def cap_for(language: Optional[str]) -> int:
    """INTEL_MAX_NEW_TOKENS_EN for English, INTEL_MAX_NEW_TOKENS for any other or unknown language."""
    return config_intel.INTEL_MAX_NEW_TOKENS_EN if is_english(language) else config_intel.INTEL_MAX_NEW_TOKENS


def apply(gen_config: Any, language: Optional[str], requested: Optional[int] = None) -> int:
    """Set ``gen_config.max_new_tokens`` for ``language``; a caller's own value wins."""
    cap = int(requested) if requested else cap_for(language)
    gen_config.max_new_tokens = cap
    logger.debug("[Intel] max_new_tokens %d per window (language %s).", cap, language or "not known yet")
    return cap


def follow(gen_config: Any, language: Optional[str], requested: Optional[int] = None) -> None:
    """After the first chunk locked an auto-detected ``language``, give the next chunks its cap.

    A value the request named (``requested``) never moves, even when it equals the
    unknown-language cap.
    """
    if not requested and cap_for(language) != config_intel.INTEL_MAX_NEW_TOKENS:
        apply(gen_config, language)


@functools.cache
def announce() -> None:
    """Log the configured caps at INFO, once per process (the cache makes later calls no-ops)."""
    logger.info(
        "[Intel] max_new_tokens per 30 s window: %d for English (INTEL_MAX_NEW_TOKENS_EN), %d otherwise (INTEL_MAX_NEW_TOKENS).",
        config_intel.INTEL_MAX_NEW_TOKENS_EN,
        config_intel.INTEL_MAX_NEW_TOKENS,
    )
