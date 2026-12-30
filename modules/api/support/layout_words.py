"""Whether /asr asks the engine for word timings to lay subtitles out (SUBTITLE_LAYOUT_WORDS), and whose starts it corrects.

Split out of the ASR route to keep it inside the project's module-length limit.
"""

from __future__ import annotations

from modules.core import config, config_intel, config_subtitles, engine_registry, short_forms, subtitles
from modules.inference.pipeline import late_first_words


def wanted(params: dict, output_format: str) -> bool:
    """Words for the layout: SUBTITLE_LAYOUT_WORDS on and a request the server lays out (SRT/VTT, no max_line_width)."""
    if not layout_words_on():
        return False
    return subtitles.server_lays_out(params, output_format)


def with_corrected_starts(result: dict, params: dict, output_format: str) -> dict:
    """``result`` for the writer, with its bent short forms mended. A client that sets the width itself or wants words highlighted
    gets the engine's own times and text."""
    return late_first_words.for_layout(short_forms.mended(result)) if subtitles.server_lays_out(params, output_format) else result


def layout_words_on() -> bool:
    """SUBTITLE_LAYOUT_WORDS; ``auto`` (None) covers the measured cases (:func:`auto_layout_words`)."""
    setting = config_subtitles.SUBTITLE_LAYOUT_WORDS
    if setting is None:
        return auto_layout_words()
    return bool(setting)


def auto_layout_words() -> bool:
    """INTEL-WHISPER with INTEL_WORD_TIMESTAMPS on, or FASTER-WHISPER outside hybrid mode (both measured)."""
    if config.ASR_ENGINE == engine_registry.ENGINE_INTEL_WHISPER:
        return bool(config_intel.INTEL_WORD_TIMESTAMPS)
    return config.ASR_ENGINE == engine_registry.ENGINE_FASTER_WHISPER and not getattr(config, "HYBRID_ENGINES", False)
