"""INTEL-WHISPER's segments for the subtitle layout, with a late start put back to where the voice was heard.

Two things make a line start after its first word was said, and the speech detector tells both (``speech_starts``):

- "Oh, ... look at that": a pause follows the first word, and the decoder puts the word after the pause. The segment's own
  start was right, and speech was heard to start there. The word goes back to it.
- The segment starts after its first word, although somebody speaks for most of the time between. It starts at the word.

Neither goes to before the last word of the segment before it, whose line would have to go off while it's still said, nor to
before that segment's start, or its end when it has no words. And neither goes back by more than 1.5 s. A word or a voice
further away belongs to something else more often than to the line.

"Well, ... I don't know" is another case: the first word was said alone, and the decoder put it right before the second
one, after the pause. The detector heard speech before the pause, and no word lies in it. The line starts there, up to 3 s
earlier, and no word moves (``HEARD_START``). So does the line of a segment that starts after its first word with too little
speech between for the rule above. It starts at the word. Over silence it stays: there the word's time is wrong. A segment
that one of the first two rules has put right is left alone.
The times of a JSON answer stay as they are.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from typing import Any

from modules.core import config_subtitles
from modules.core.subtitle_times import HEARD_START
from modules.inference.pipeline.early_first_words import TITLES
from modules.inference.pipeline.speech_starts import STEP_SEC

#: The detector hears a start this long after the voice begins.
_LAG_SEC = 0.25
#: A first word that ends with one of these was said by itself.
_MARKS = tuple(",.?!…-—")
#: A first word is late from this long after its segment's start.
_LATE_WORD_SEC = 0.3
#: Speech that starts from this long before to this long after the segment's start is the segment's first word.
_BEFORE_SEC, _AFTER_SEC = 0.15, 0.6
#: A segment is late from this long after its first word, with speech for at least this share of the time between.
_LATE_SEGMENT_SEC, _SPOKEN_SHARE = 0.2, 0.6
#: A start goes back by at most this much, else it stays.
_LONGEST_MOVE_SEC = 1.5
#: Two segments' words may overlap by this much.
_OVERLAP_SEC = 0.05
#: A first word this close to the second was put there by the decoder. Its line goes back to speech without a word by at most this much.
_GLUED_SEC, _LONGEST_WAY_BACK_SEC = 0.05, 3.0
#: Speech with a shorter silence in it is one stretch. A stretch that ends less than this before a word holds the word.
_ONE_STRETCH_SEC, _HOLDS_WORD_SEC = 0.3, 0.1
#: A last word can end this much later than the engine says.
_WORD_GOES_ON_SEC = 0.35

_NO_WORD_YET = -1.0


def corrected(segments: list[dict[str, Any]], starts: Sequence[float], voiced: Sequence[Sequence[int]]) -> list[dict[str, Any]]:
    """``segments``, the late ones as corrected copies. ``starts`` in seconds, ``voiced`` in the detector's steps."""
    out, before, stretches = [], _NO_WORD_YET, _joined(voiced)
    for segment, following in zip(segments, [*segments[1:], None]):
        if segment.get("words"):
            mended = _with_its_start(_with_its_first_word(segment, before, starts), before, voiced)
            segment = mended if mended is not segment else _with_a_heard_start(segment, following, before, stretches)
        before = max(before, _earliest_after(segment))
        out.append(segment)
    return out


def _earliest_after(segment: dict[str, Any]) -> float:
    """Where the next segment may start: when this one's last word is said, and never before this one starts, or their texts swap."""
    words = segment.get("words")
    return max(segment["start"], words[-1]["end"] - _OVERLAP_SEC) if words else segment["end"]


def _with_its_first_word(segment: dict[str, Any], before: float, starts: Sequence[float]) -> dict[str, Any]:
    """The segment with a first word that was said alone at the segment's start put back there."""
    first, *others = segment["words"]
    said_alone = bool(others) and first["word"].strip().endswith(_MARKS)
    start = _heard_at(segment["start"], first["start"], starts) if said_alone else None
    if start is None or start < before:
        return segment
    return {**segment, "words": [{**first, "start": start}, *others]}


def _heard_at(start: float, word: float, starts: Sequence[float]) -> float | None:
    """When the voice began that was heard around ``start`` and clearly, but not long before ``word``. Never before ``start``."""
    if word - start <= _LATE_WORD_SEC:
        return None
    low = max(start - _BEFORE_SEC, word - _LONGEST_MOVE_SEC) + _LAG_SEC
    high = min(start + _AFTER_SEC + _LAG_SEC, word - _LATE_WORD_SEC + _LAG_SEC)
    index = bisect_left(starts, low)
    return max(start, starts[index] - _LAG_SEC) if index < len(starts) and starts[index] <= high else None


def _with_its_start(segment: dict[str, Any], before: float, voiced: Sequence[Sequence[int]]) -> dict[str, Any]:
    """The segment starting at its first word, if that was said shortly before it."""
    first, start = segment["words"][0]["start"], segment["start"]
    if not _LATE_SEGMENT_SEC < start - first <= _LONGEST_MOVE_SEC or first < before:
        return segment
    return {**segment, "start": first} if _spoken_share(voiced, first, start) >= _SPOKEN_SHARE else segment


def _spoken_share(voiced: Sequence[Sequence[int]], low: float, high: float) -> float:
    """The share of the detector's steps from ``low`` to ``high`` seconds that are speech."""
    first, end = int(low / STEP_SEC), int(high / STEP_SEC) + 1
    index = max(bisect_left(voiced, [first]) - 1, 0)
    spoken = 0
    while index < len(voiced) and voiced[index][0] < end:
        spoken += max(0, min(voiced[index][1], end) - max(voiced[index][0], first))
        index += 1
    return spoken / (end - first)


def _joined(voiced: Sequence[Sequence[int]]) -> list[list[float]]:
    """The detector's speech in seconds, with short silences filled."""
    stretches: list[list[float]] = []
    for first, last in voiced:
        if stretches and first * STEP_SEC - stretches[-1][1] <= _ONE_STRETCH_SEC:
            stretches[-1][1] = last * STEP_SEC
        else:
            stretches.append([first * STEP_SEC, last * STEP_SEC])
    return stretches


def _with_a_heard_start(
    segment: dict[str, Any], following: dict[str, Any] | None, before: float, stretches: Sequence[Sequence[float]]
) -> dict[str, Any]:
    """The segment with a ``HEARD_START`` for its line, if its first word was said earlier."""
    start = _in_speech_without_a_word(segment, stretches)
    if _is_unusable(start, before) and not _needs_the_next_line(segment, following):
        start = _at_its_word(segment, stretches)
    return segment if _is_unusable(start, before) else {**segment, HEARD_START: start}


def _is_unusable(start: float | None, before: float) -> bool:
    """Whether the line can't start there: nothing was heard, or it's before the last word ahead."""
    return start is None or start < before


def _in_speech_without_a_word(segment: dict[str, Any], stretches: Sequence[Sequence[float]]) -> float | None:
    """When the speech before a first word began that was said alone but put right before the second word."""
    if not _is_glued(segment["words"]):
        return None
    word = segment["words"][0]["start"]
    heard = word + _LAG_SEC - _HOLDS_WORD_SEC
    index = bisect_left(stretches, [heard]) - 1
    if index < 0 or stretches[index][1] > heard:
        return None
    start = max(0.0, stretches[index][0] - _LAG_SEC)
    return start if max(word, segment["start"]) - start <= _LONGEST_WAY_BACK_SEC else None


def _is_glued(words: list[dict[str, Any]]) -> bool:
    """Whether the first word was said by itself and has no pause behind it all the same."""
    return len(words) > 1 and _is_said_alone(words[0]["word"].strip()) and words[1]["start"] - words[0]["end"] < _GLUED_SEC


def _is_said_alone(word: str) -> bool:
    """Whether a mark ends it. A title's period doesn't end it, and a mark by itself is no word."""
    return word.endswith(_MARKS) and word.lower() not in TITLES and any(map(str.isalnum, word))


def _at_its_word(segment: dict[str, Any], stretches: Sequence[Sequence[float]]) -> float | None:
    """The first word's start, if the segment starts later than that and somebody was heard between the two."""
    first, start = segment["words"][0]["start"], segment["start"]
    if not _LATE_SEGMENT_SEC < start - first <= _LONGEST_MOVE_SEC:
        return None
    return first if _is_heard_between(first, start, stretches) else None


def _is_heard_between(low: float, high: float, stretches: Sequence[Sequence[float]]) -> bool:
    """Whether any speech lies between the two times."""
    index = bisect_left(stretches, [high]) - 1
    return index >= 0 and stretches[index][1] > low


def _needs_the_next_line(segment: dict[str, Any], following: dict[str, Any] | None) -> bool:
    """Whether the line is too short to stand alone, and the next one starts before its last word is surely over.

    The layout shows the two together. With an earlier start the line would stand alone and go off in its last word.
    """
    if following is None:
        return False
    ends = max(following["start"], (following.get("words") or [following])[0]["start"]) - config_subtitles.SUBTITLE_MIN_GAP
    is_short = ends - segment["start"] < config_subtitles.SUBTITLE_MIN_DURATION
    return is_short and ends < segment["words"][-1]["end"] + _WORD_GOES_ON_SEC
