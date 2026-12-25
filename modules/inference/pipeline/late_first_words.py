"""Corrects the starts of late lines for the subtitle layout: here FASTER-WHISPER's, in ``intel_first_words`` INTEL-WHISPER's.

faster-whisper shortens a long first and second word after a pause (transcribe.py, ``add_word_timestamps``). It takes
the silence to lie before both words and puts the first right before the second. In "Uh, ... here's the thing" the
pause comes after the first word, so that word and its subtitle line start late by the whole pause.

The rule leaves a mark, two first words of the same length. INTEL-WHISPER and PARAKEET give their words in fixed steps,
where equal lengths mean nothing, so this is only for FASTER-WHISPER's answers. The line then starts where the speech
detector last heard somebody start to speak (``speech_starts``), as far as the layout has room for it. If that is long
before the first word, the line stays. The word times of a JSON answer stay faster-whisper's own.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from typing import Any

from modules.core import config_subtitles, engine_registry
from modules.core.subtitle_layout import HEARD_START
from modules.core.subtitle_times import span
from modules.inference.pipeline import early_first_words, intel_first_words, speech_starts

#: The mark: a first word at least this long and a second one of the same length, but for the rounding of four times.
_SHORTEST_SEC, _ROUNDING_SEC = 0.3, 0.0121
#: The detector hears a start this long after the voice begins (``intel_timing.START_LEAD_SEC``).
_DETECTOR_LAG_SEC = 0.3
#: A line moves only if speech began at most this long before its first word, the detector's lag taken off. A beginning
#: further back belongs to another sound: the line's own was too quiet for the detector.
_LONGEST_PAUSE_SEC = 1.5
#: The detector fills the audio up to a whole step of 32 ms, so a scan of all of it is at most this much off the answer's
#: length. The starts of a part count from the part's beginning. A part this close in length moves them by no more than this.
_SAME_LENGTH_SEC = 0.1


def for_layout(result: dict[str, Any]) -> dict[str, Any]:
    """``result``, or a copy of it for the subtitle layout with FASTER-WHISPER's or INTEL-WHISPER's wrong starts corrected."""
    starts, voiced = _heard_in_all_of(result)
    segments = result.get("segments", [])
    placed = _early_placed(segments, voiced)
    corrected = _late_corrected(placed, starts, voiced)
    if corrected is segments:
        return result
    return {**result, "segments": [new if new is not old else late for old, new, late in zip(segments, placed, corrected)]}


def _early_placed(segments: list[dict[str, Any]], voiced: list[list[int]]) -> list[dict[str, Any]]:
    """FASTER-WHISPER's segments with an early first word moved (``early_first_words``). The rule for late lines leaves those alone."""
    if not (voiced and config_subtitles.SUBTITLE_REPAIR_EARLY_STARTS and speech_starts.engine() == engine_registry.ENGINE_FASTER_WHISPER):
        return segments
    return early_first_words.corrected(segments, voiced)


def _late_corrected(segments: list[dict[str, Any]], starts: list[float], voiced: list[list[int]]) -> list[dict[str, Any]]:
    correct = _CORRECTIONS.get(speech_starts.engine()) if config_subtitles.SUBTITLE_REPAIR_LATE_STARTS else None
    return correct(segments, starts, voiced) if correct and (starts or voiced) else segments


def _heard_in_all_of(result: dict[str, Any]) -> tuple[list[float], list[list[int]]]:
    """What the detector heard, if it scanned all of the audio. The times of a part count from the part's beginning."""
    seconds, starts, voiced = speech_starts.heard() or (0.0, [], [])
    whole = abs(seconds - (result.get("video_duration_sec") or 0.0)) < _SAME_LENGTH_SEC
    return (starts, voiced) if whole else ([], [])


def _marked_as_heard(segments: list[dict[str, Any]], starts: Sequence[float], _voiced: Any) -> list[dict[str, Any]]:
    """FASTER-WHISPER's segments, the marked ones with :data:`HEARD_START`."""
    ends = [0.0, *(span(segment)[1] for segment in segments)]
    return [{**segment, **_heard(segment, before, starts)} for before, segment in zip(ends, segments)]


def _heard(segment: dict[str, Any], before: float, starts: Sequence[float]) -> dict[str, float]:
    """Where a marked segment was heard to start, if that is after ``before``, the end of the segment before it, and not long ago."""
    words = segment.get("words") or []
    if not _marked(words):
        return {}
    first = span(words[0])[0]
    earliest = max(before, first - _LONGEST_PAUSE_SEC + _DETECTOR_LAG_SEC)
    last = starts[: bisect_left(starts, first)][-1:]
    return {HEARD_START: last[0] - _DETECTOR_LAG_SEC} if last and last[0] > earliest else {}


def _marked(words: list[dict[str, Any]]) -> bool:
    lengths = [end - start for start, end in map(span, words[:2])]
    return len(lengths) == 2 and lengths[0] >= _SHORTEST_SEC and abs(lengths[0] - lengths[1]) <= _ROUNDING_SEC


_CORRECTIONS = {
    engine_registry.ENGINE_FASTER_WHISPER: _marked_as_heard,
    engine_registry.ENGINE_INTEL_WHISPER: intel_first_words.corrected,
}
