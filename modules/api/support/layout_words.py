"""Whether /asr asks the engine for word timings to lay subtitles out (SUBTITLE_LAYOUT_WORDS).

Split out of the ASR route to keep it inside the project's module-length limit.
"""

from __future__ import annotations

from modules.core import config, config_intel, config_subtitles, engine_registry, subtitles


def wanted(params: dict, output_format: str) -> bool:
    """Words for the layout: SUBTITLE_LAYOUT_WORDS on and a request the server lays out (SRT/VTT, no max_line_width)."""
    # WhisperX returns no word timings and warns about the option on every call.
    if not layout_words_on() or config.ASR_ENGINE == engine_registry.ENGINE_WHISPERX:
        return False
    return subtitles.server_lays_out(params, output_format)


def layout_words_on() -> bool:
    """SUBTITLE_LAYOUT_WORDS; ``auto`` (None) covers the measured cases (:func:`auto_layout_words`)."""
    setting = config_subtitles.SUBTITLE_LAYOUT_WORDS
    if setting is None:
        return auto_layout_words()
    return bool(setting)


def auto_layout_words() -> bool:
    """INTEL-WHISPER with INTEL_WORD_TIMESTAMPS on, or FASTER-WHISPER on the CPU outside hybrid mode (both measured)."""
    if config.ASR_ENGINE == engine_registry.ENGINE_INTEL_WHISPER:
        return bool(config_intel.INTEL_WORD_TIMESTAMPS)
    on_cpu = str(config.DEVICE).upper() == "CPU" and not getattr(config, "HYBRID_ENGINES", False)
    return config.ASR_ENGINE == engine_registry.ENGINE_FASTER_WHISPER and on_cpu
