"""Leaves out what FASTER-WHISPER writes for a last window of one frame, 0.01 s.

A window ends where the audio does, so the last one can be a single frame. The decoder still writes something for it, such
as "Thank you.", and word timing counts in steps of two frames, so it has none to give. faster-whisper then fails with an
IndexError, and with it the whole film, at every try.
"""

from __future__ import annotations

import functools
from typing import Any


def skip(library_model: Any) -> None:
    """Have faster-whisper's model class drop such a window's text before its words are timed.

    On the class, and once: on a loaded model it would hold that model, which then stayed in memory after its unload.
    """
    timed = library_model.add_word_timestamps
    if hasattr(timed, "__wrapped__"):
        return

    @functools.wraps(timed)
    def _add_word_timestamps(
        self: Any, segments: list, tokenizer: Any, encoder_output: Any, num_frames: int, *args: Any, **kwargs: Any
    ) -> Any:
        if num_frames < 2:
            for window in segments:
                window.clear()
            return kwargs.get("last_speech_timestamp")
        return timed(self, segments, tokenizer, encoder_output, num_frames, *args, **kwargs)

    library_model.add_word_timestamps = _add_word_timestamps
