"""Pad an INTEL chunk past a 30-second window boundary so OpenVINO GenAI never decodes a sliver.

OpenVINO GenAI decodes in 30-second windows. Audio that ends a few samples past a window
boundary leaves a last window of almost nothing, and with word timestamps on its DTW pass
then aligns over (next to) no audio frames and crashes the process with SIGSEGV
(openvino-genai 2026.5.1, CPU and GPU alike; openvinotoolkit/openvino.genai#5262).
Reproduced with nothing but zeros: 120 s + 171 samples crashes, 120 s exactly does not;
without word timestamps the same input decodes. Plugin windows cut from films ended like that.

How much is added is ``INTEL_WINDOW_PAD_SEC`` (1 s), never past the next window boundary. Padding
all the way to the boundary made GenAI decode one more window of zeros on every plugin window
measured: its windows start where the last segment ended, not on 30 s steps, so the window that
reaches the real end leaves most of the padding for one more. 30 restores whole windows.

Output can differ from an unpadded decode only in the last, partial window: Whisper's text
invented in trailing silence may change, and ends no longer run past the audio.

Zeros added at the end change nothing the decoder hears before them, but Whisper invents text
in silence ("Thank you."), so everything that starts in the padding is dropped again and ends
are held to the real audio.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from modules.core import config_intel

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 30 * SAMPLE_RATE


def padded(audio: Any) -> tuple[Any, float]:
    """``(audio with INTEL_WINDOW_PAD_SEC of zeros added, at most to the next 30 s boundary, the original length in seconds)``.

    Anything but a NumPy array is passed through as it is.
    """
    if not isinstance(audio, np.ndarray):
        return audio, 0.0
    original = len(audio) / SAMPLE_RATE
    short = min(-len(audio) % WINDOW_SAMPLES, int(round(config_intel.INTEL_WINDOW_PAD_SEC * SAMPLE_RATE)))
    if not short:
        return audio, original
    return np.concatenate([audio, np.zeros(short, dtype=audio.dtype)]), original


def trimmed(result: Any, original_sec: float) -> Any:
    """``result`` without the chunks and words that start in the padding, their ends held to the audio.

    Returns a plain object carrying what the engine reads (``chunks``, ``words``, ``language``);
    the result itself is returned unchanged when nothing was padded.
    """
    return SimpleNamespace(
        chunks=_within(getattr(result, "chunks", None), original_sec),
        words=_within(getattr(result, "words", None), original_sec),
        language=getattr(result, "language", None),
    )


def _within(items: Any, end_sec: float) -> Any:
    """The items that start before ``end_sec``, held to it; None stays None."""
    if items is None:
        return None
    return [_held(item, end_sec) for item in items if float(item.start_ts) < end_sec]


def _held(item: Any, end_sec: float) -> Any:
    """A chunk or word whose end does not pass ``end_sec`` (an open end, -1, stays open)."""
    end = float(item.end_ts)
    if end <= end_sec:
        return item
    return SimpleNamespace(**{**_fields(item), "end_ts": end_sec})


def _fields(item: Any) -> dict[str, Any]:
    names = ("start_ts", "end_ts", "text", "word", "token_ids")
    return {name: getattr(item, name) for name in names if hasattr(item, name)}
