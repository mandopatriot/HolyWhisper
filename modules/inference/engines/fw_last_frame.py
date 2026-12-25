"""Leaves out what FASTER-WHISPER writes for a last window of one frame, 0.01 s.

A window ends where the audio does, so the last one can be a single frame. The decoder still writes something for it, such
as "Thank you.", and word timing counts in steps of two frames, so it has none to give. faster-whisper then fails with an
IndexError, and with it the whole film, at every try.
"""

from __future__ import annotations

import functools
from typing import Any


def skipped(model: Any) -> Any:
    """``model``, with such a window's text dropped before its words are timed."""
    timed = model.add_word_timestamps

    @functools.wraps(timed)
    def _add_word_timestamps(segments: list, tokenizer: Any, encoder_output: Any, num_frames: int, *args: Any, **kwargs: Any) -> Any:
        if num_frames < 2:
            for window in segments:
                window.clear()
            return kwargs.get("last_speech_timestamp")
        return timed(segments, tokenizer, encoder_output, num_frames, *args, **kwargs)

    model.add_word_timestamps = _add_word_timestamps
    return model
