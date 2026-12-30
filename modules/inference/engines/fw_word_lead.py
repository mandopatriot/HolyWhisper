"""Moves FASTER-WHISPER's words later by their steady lead (``FW_WORD_LEAD_SEC``).

faster-whisper times words the way OpenVINO GenAI does, from the decoder's cross-attention, so
they start early by the same steady amount INTEL-WHISPER already corrects (intel_words.lead_for).
"""

from __future__ import annotations

import dataclasses
from typing import Any

from modules.core import config_fw_words, whisper_family


def lead_for(model: Any) -> float:
    """The word lead for ``model`` (a directory or hub id): ``FW_WORD_LEAD_SEC`` when it is set, else the model's own."""
    if not config_fw_words.FW_WORD_LEAD_SET and whisper_family.is_turbo(str(model or "")):
        return config_fw_words.FW_WORD_LEAD_TURBO_SEC
    return config_fw_words.FW_WORD_LEAD_SEC


def corrected(result: tuple, lead: float) -> tuple:
    """faster-whisper's ``(segments, info)``, with the words ``lead`` later but never past the end of the audio.

    Near that end a time moves at most half of what is left. Moved up to the end itself, a word that
    starts just before it would have no length.

    A segment with words starts at its first word and ends at its last (faster-whisper sets both
    from them), so its own times move with them. One without words is passed on as it is.
    """
    segments, info = result
    return (_moved(segment, lead, info.duration) if segment.words else segment for segment in segments), info


def _moved(segment: Any, lead: float, duration: float) -> Any:
    def later(time: float) -> float:
        return time + max(0.0, min(lead, (duration - time) / 2))

    words = [dataclasses.replace(word, start=later(word.start), end=later(word.end)) for word in segment.words]
    return dataclasses.replace(segment, start=later(segment.start), end=later(segment.end), words=words)
