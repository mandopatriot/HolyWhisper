"""Shortens a segment's first word where it stretches back over the pause before it.

Whisper's word times give the pause before a line to the line's first word. faster-whisper only limits
that word to twice the segment's usual word length, and so does INTEL-WHISPER (intel_words), so after a
pause "In" or "Let" is 0.4 to 0.5 s long and a cue timed from words starts up to 0.3 s before the voice.
Its end is right, so its start moves up. Only for Whisper's words: PARAKEET times its own from the voice.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Iterator
from typing import Any

#: A first word may be this long, and this much longer for each of its letters: 0.28 s for "In", 0.52 s for "Tomorrow".
FIRST_WORD_SEC = 0.2
LETTER_SEC = 0.04
#: Latin, Greek and Cyrillic. In other scripts a letter can be a syllable or a word, and a digit always is one.
_LETTERS = re.compile(r"[A-Za-z\u00c0-\u024f\u0370-\u04ff]+")
#: A segment that starts this close to its first word starts with it. INTEL-WHISPER rounds segment times to 1 ms.
_SAME_SEC = 0.001


def shortened(result: tuple) -> tuple:
    """An engine's ``(segments, info)``, with no segment's first word longer than its letters need."""
    segments, info = result
    return in_stream(segments), info


def in_stream(segments: Iterable[Any]) -> Iterator[Any]:
    """:func:`shortened` for the segments alone. Closing it closes the decoder's stream, which releases a paused job's worker."""
    try:
        for segment in segments:
            yield _shortened(segment) if segment.words else segment
    finally:
        close = getattr(segments, "close", None)
        if close:
            close()


def _shortened(segment: Any) -> Any:
    """The segment with its first word shortened. A segment that starts with that word still does, any other keeps its start."""
    first = segment.words[0]
    start = max(first.start, first.end - _longest(first.word.strip()))
    if start == first.start:
        return segment
    begins = min(start, segment.end) if abs(segment.start - first.start) < _SAME_SEC else segment.start
    return dataclasses.replace(segment, start=begins, words=[dataclasses.replace(first, start=start), *segment.words[1:]])


def _longest(text: str) -> float:
    """The most seconds a first word may last; no limit for numbers, initials ("FBI") and other scripts."""
    letters = "".join(filter(str.isalnum, text))
    if not _LETTERS.fullmatch(letters) or letters[1:].isupper():
        return math.inf
    return FIRST_WORD_SEC + LETTER_SEC * len(letters)
