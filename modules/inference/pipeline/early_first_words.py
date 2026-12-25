"""Puts a first word that faster-whisper left before a long silence back to the words it was said with, for the subtitle layout.

The library decodes the speech with the silences cut out and then maps every word back to the film. A sentence that
starts right after such a cut can have its first word on the wrong side: "I" at 12:36 and "remember playing here" at
13:35. The layout then shows the word by itself long before the rest, or, after a pause under 5 s, the whole line too early.

Two things tell such a word from one that was really said before the pause. It starts a sentence and has no mark after
it, and the speech detector heard nobody where it stands, but somebody soon after the second word starts
(``speech_starts``). The detector hears a start late, so it's asked a little past the word's end as well. With a comma
("Oh, ... sorry") the pause has to be longer, since "Sonya, ... what are you doing?" is a pause somebody makes. Text that
came all lowercase has no marks at all, so a missing one says nothing and the word stays.

The word goes right before the second one and keeps its length. The word times of a JSON answer stay faster-whisper's own.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from modules.core.subtitle_times import span
from modules.inference.pipeline.speech_starts import STEP_SEC

#: The silence after the first word, and after one with a comma.
_SILENCE_SEC, _COMMA_SILENCE_SEC = 2.0, 5.0
#: Speech for more than this share of the word: somebody said it there. The end of the line before may reach into it.
_HEARD_SHARE = 0.5
#: The detector hears a start this long after the voice begins, so a word that was said can be heard this long after its end.
_DETECTOR_LAG_SEC = 0.3
#: Somebody has to be heard at most this long after the second word starts. Under music the detector is late with a start.
_HEARD_WITHIN_SEC = 2.5
#: These end with a period and go on.
_TITLES = frozenset({"mr.", "mrs.", "ms.", "dr."})


def corrected(segments: list[dict[str, Any]], voiced: Sequence[Sequence[int]]) -> list[dict[str, Any]]:
    """``segments``, each one whose first word stands before a silence as a copy with that word moved. The others are the same objects."""
    ends = [0.0, *(span(segment)[1] for segment in segments)]
    return [_with_its_words(segment, before, voiced) for before, segment in zip(ends, segments)]


def _with_its_words(segment: dict[str, Any], before: float, voiced: Sequence[Sequence[int]]) -> dict[str, Any]:
    """``segment`` with its first word right before the second, but not before ``before``, the end of the segment before it."""
    words = segment.get("words") or []
    if len(words) < 2 or not _left_behind(words, voiced):
        return segment
    (start, end), second = span(words[0]), span(words[1])[0]
    moved = max(second - (end - start), before)
    if not start < moved < second:
        return segment
    return {**segment, "start": moved, "words": [{**words[0], "start": moved, "end": second}, *words[1:]]}


def _left_behind(words: list[dict[str, Any]], voiced: Sequence[Sequence[int]]) -> bool:
    """Whether the first word belongs to the ones after the silence behind it."""
    (start, end), second = span(words[0]), span(words[1])[0]
    if second - end < _silence_needed(str(words[0].get("word") or "").strip()):
        return False
    said = _heard(voiced, start, end + _DETECTOR_LAG_SEC) > _HEARD_SHARE * (end - start)
    return not said and _heard(voiced, second, second + _HEARD_WITHIN_SEC) > 0


def _silence_needed(word: str) -> float:
    if not word[:1].isupper():
        return float("inf")
    if word[-1:].isalnum() or word.lower() in _TITLES:
        return _SILENCE_SEC
    return _COMMA_SILENCE_SEC if word.endswith(",") else float("inf")


def _heard(voiced: Sequence[Sequence[int]], start: float, end: float) -> float:
    """The seconds of speech from ``start`` to ``end``."""
    return sum(max(0.0, min(end, last * STEP_SEC) - max(start, first * STEP_SEC)) for first, last in voiced)
