"""How many tokens INTEL-WHISPER may decode in one 30 s window (``max_new_tokens``), by language.

OpenVINO GenAI's long-form decoding gives every 30 s window its own generation, so the cap
applies per window. A window that loops can run to it and keep the memory it needed
(openvinotoolkit/openvino.genai#5263); one that stops short of it is unchanged. On CPU
(docs/TUNING.md) English film audio never used more than 150 content tokens in a window,
and 224 left every English transcript identical while cutting a looping clip's tokens,
time and memory. On the Arc A380, 224 slowed 20 English windows by 7.4% (16 of the 18
with speech slower), with the same text on 19. The English default is kept per device
(ENGLISH_CAP_GPU), but it's 224 on every device for now: at 448 on the A380 a long film (Cars) left the worker at 6670 MiB, past the
card's 5784, so the GPU default is back at 224 like the CPU's, until something limits a
loop's memory during the request. INTEL_MAX_NEW_TOKENS_EN, when set, wins on any device. Dense speech
in other scripts used up to 336, so other languages get INTEL_MAX_NEW_TOKENS (448 by default).

The language is the request's, or the one detected before decoding. Auto-detection on
the engine's first chunk is decoded with INTEL_MAX_NEW_TOKENS, and the cap follows the
locked language from the next chunk on.
"""

from __future__ import annotations

import functools
import importlib
import logging
from typing import Any, Optional

from modules.core import config_intel

logger = logging.getLogger(__name__)


def is_english(language: Optional[str]) -> bool:
    """Whether ``language`` ("en", "English", "<|en|>", or with a region: "en-US", "en_GB") names English."""
    name = str(language or "").strip().strip("<|>").lower().replace("_", "-")
    return name.split("-", 1)[0] in ("en", "english")


#: English's cap when INTEL_MAX_NEW_TOKENS_EN isn't set, by the engine's device.
#: 448 was 8-14% faster on the A380 with the same text, but took Cars' worker to 6670 MiB
#: (224: 5677; the card has 5784): window 8, docs/TUNING.md. A GPU value is one constant here.
ENGLISH_CAP_GPU = 224
ENGLISH_CAP_CPU = 224


def english_cap(device: Optional[str]) -> int:
    """INTEL_MAX_NEW_TOKENS_EN when set; otherwise ENGLISH_CAP_CPU on the CPU and ENGLISH_CAP_GPU elsewhere (both 224)."""
    if config_intel.INTEL_MAX_NEW_TOKENS_EN is not None:
        return config_intel.INTEL_MAX_NEW_TOKENS_EN
    return ENGLISH_CAP_CPU if str(device or "").upper().startswith("CPU") else ENGLISH_CAP_GPU


def cap_for(language: Optional[str], device: Optional[str] = None) -> int:
    """English's cap for an English ``language``, INTEL_MAX_NEW_TOKENS for any other or unknown one."""
    return english_cap(device) if is_english(language) else config_intel.INTEL_MAX_NEW_TOKENS


def apply(gen_config: Any, language: Optional[str], requested: Optional[int] = None, device: Optional[str] = None) -> int:
    """Set ``gen_config.max_new_tokens`` for ``language`` on ``device``; a caller's own value wins."""
    announce(str(device or "").upper())
    cap = int(requested) if requested else cap_for(language, device)
    gen_config.max_new_tokens = cap
    logger.debug("[Intel] max_new_tokens %d per window (language %s).", cap, language or "not known yet")
    return cap


def follow(gen_config: Any, language: Optional[str], requested: Optional[int] = None, device: Optional[str] = None) -> None:
    """After the first chunk locked an auto-detected ``language``, give the next chunks its cap.

    A value the request named (``requested``) never moves, even when it equals the
    unknown-language cap.
    """
    if not requested and cap_for(language, device) != config_intel.INTEL_MAX_NEW_TOKENS:
        apply(gen_config, language, device=device)


@functools.cache
def announce(device: str) -> None:
    """Log the caps at INFO, once per device and process (the cache makes later calls no-ops)."""
    logger.info(
        "[Intel] max_new_tokens per 30 s window on %s: %d for English (INTEL_MAX_NEW_TOKENS_EN%s), %d otherwise (INTEL_MAX_NEW_TOKENS).",
        device or "an unknown device",
        english_cap(device),
        "" if config_intel.INTEL_MAX_NEW_TOKENS_EN is not None else ", unset: the device's default",
        config_intel.INTEL_MAX_NEW_TOKENS,
    )


def guard_for(engine: Any, gen_config: Any, word_timestamps: bool) -> Any:
    """The request's in-request memory guard (``intel_token_guard.for_request``).

    Imported on use: the guard module imports this one, and intel_engine reaches it from here so
    its own import line, and so its length, stay as they are.
    """
    return importlib.import_module("modules.inference.engines.intel_token_guard").for_request(engine, gen_config, word_timestamps)
