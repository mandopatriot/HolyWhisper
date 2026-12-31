"""Keeps a phrase whole over the end of a decoder segment (``subtitle_layout``, the rule ``phrases``).

The layout lays out one segment at a time, and a segment can end in the middle of a phrase: "We left the" and "house at noon."
Up to three words then move from the last cue of the one to the first cue of the next, "We left" and "the house at noon.",
when the break is clearly better there by the layout's own costs (``subtitle_breaks``). A whole cue of up to three words can go.
They're shown from the time they're said, so no word comes late, and the cue they leave ends with its own last word.

Both cues need word times, less than a second between them, and the same kind of speech, sung or spoken. No word moves before a
capital other than "I": there the phrase was often complete, and only its mark is missing. Nor before a dash, a note or a
bracket. A cue that starts where it was heard to (``HEARD_START``) stays as it is, and so does one that starts after its own
first word: that word's time is wrong. The cue that is left stays up long enough to be read. Only English lines change, because
the costs know English words.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable
from typing import NamedTuple

from modules.core import config_subtitles, short_forms, subtitle_breaks, unspaced_text
from modules.core.subtitle_times import HEARD_START, LAST_WORD_END, span, start_of

#: A cue's keys while it's laid out: what its text may be broken between, and each one's start and end where the words give them.
TOKENS, TIMES = "layout_tokens", "layout_times"
#: The most words that move. A cue that has no more than that can go whole.
_MOST_WORDS = 3
#: How much better the break has to be, and what each word costs that moves. In the units of ``subtitle_breaks.cost``.
_GAIN, _WORD_PRICE = 2.5, 0.5
#: The next word starts this soon after the last one, or up to this much before its end.
_PAUSE_SEC, _OVERLAP_SEC = 1.0, 0.05
#: A cue that starts later than this after its first word was put there on purpose.
_LATE_CUE_SEC = 0.2
#: The cue that is left can stay up this long.
_READ_SEC = 0.8
_WORD = re.compile(r"\w+")
#: A line that begins with one of these begins something new: another speaker, a song, or a sound in brackets.
_NEW = tuple("-–—♪♫♬([")


class Page(NamedTuple):
    """What the layout knows and this step needs: whether tokens fit a cue, a cue's text for them, and the answer's language."""

    fits: Callable[[dict, list[str]], bool]
    written: Callable[[dict, list[str]], dict]
    language: str | None


def keep_times(cues: list[dict], times: list[tuple[float, float]] | None) -> None:
    """Notes in each cue of one segment when its words are said."""
    left = iter(times or [])
    for cue in cues:
        cue[TIMES] = list(itertools.islice(left, len(cue[TOKENS])))


def kept_whole(segments: Iterable[list[dict]], page: Page) -> list[dict]:
    """All cues in order. ``segments`` are the cues of one segment after the other."""
    whole: list[dict] = []
    for cues in segments:
        if whole and cues and _go_together(whole[-1], cues[0], page.language):
            whole[-1:] = _moved(whole[-1], cues[0], page)
            cues = cues[1:]
        whole.extend(cues)
    return whole


def _go_together(first: dict, second: dict, language: str | None) -> bool:
    """Whether the text can go on from one to the other."""
    if not all(_can_change(cue, language) for cue in (first, second)):
        return False
    follow_soon = -_OVERLAP_SEC <= second[TIMES][0][0] - first[TIMES][-1][1] < _PAUSE_SEC
    return follow_soon and _is_same_kind(first, second) and _may_go_on(first[TOKENS][-1], _next_word(second[TOKENS]))


def _can_change(cue: dict, language: str | None) -> bool:
    """English with word times. A text that is broken elsewhere than at its spaces has no words to move."""
    return bool(cue.get(TIMES)) and short_forms.is_english(cue, language) and not unspaced_text.applies(cue["text"])


def _is_same_kind(first: dict, second: dict) -> bool:
    """Both sung or both spoken, and the second starts with its first word, not where it was put."""
    in_place = HEARD_START not in second and start_of(second) - second[TIMES][0][0] <= _LATE_CUE_SEC
    return in_place and bool(first.get("sung")) == bool(second.get("sung"))


def _may_go_on(last: str, following: str) -> bool:
    """No capital but the one of "I" and "I'm", and no closing note. A sentence end needs no check, no break is better than that."""
    return bool(_WORD.search(last)) and (following == "I" or bool(following) and not following[0].isupper())


def _next_word(tokens: list[str]) -> str:
    """The first word without the signs before it, "" when there are only signs or one that begins something new. "I'm" gives "I"."""
    word = None if tokens[0].startswith(_NEW) else _WORD.search(" ".join(tokens))
    return word[0] if word else ""


def _moved(first: dict, second: dict, page: Page) -> list[dict]:
    """The two cues with the break where it's best, one cue when all of the first moved, or the same two."""
    tokens, times, count = first[TOKENS] + second[TOKENS], first[TIMES] + second[TIMES], len(first[TOKENS])
    room = _room_left(first, times)
    fitting = filter(lambda at: room(at) and _fits(at, tokens, times, first, page), _places(count, _next_word(tokens[count:])))
    best = min(fitting, key=lambda at: _price(tokens, at, count), default=count)
    if _price(tokens, count, count) - _price(tokens, best, count) < _GAIN:
        return [first, second]
    start = max(round(min(times[best][0], span(second)[1]), 3), start_of(first))  # their order never changes
    rest = {**second, **page.written(second, tokens[best:]), TIMES: times[best:], "start": start}
    if best == 0:
        return [_in_place_of(first, rest)]
    end = times[best - 1][1]
    left = {**first, **page.written(first, tokens[:best]), TIMES: times[:best], "end": max(end, start_of(first)), LAST_WORD_END: end}
    return [left, rest]


def _places(count: int, following: str) -> range:
    """The breaks inside the first cue, and the one before it when the next cue goes on with a small letter."""
    first = 0 if following[:1].islower() else 1
    return range(max(count - _MOST_WORDS, first), count)


def _room_left(first: dict, times: list[tuple[float, float]]) -> Callable[[int], bool]:
    """Whether the cue that is left before a break stays up long enough, and isn't cut off by a word that was timed too early.

    When all of the first goes, the one cue has to keep the start that was put right. A word that was said before the cue's written
    start stays: the next cue can't start before that, and the word would come late.
    """
    begins, written = first.get(HEARD_START, start_of(first)), start_of(first) + config_subtitles.SUBTITLE_MIN_GAP

    def room(at: int) -> bool:
        if not at:
            return times[-1][1] - begins <= config_subtitles.SUBTITLE_MAX_DURATION
        return times[at][0] > written and times[at][0] - begins >= _READ_SEC and times[at][0] - times[at - 1][1] >= -_OVERLAP_SEC

    return room


def _fits(at: int, tokens: list[str], times: list[tuple[float, float]], cue: dict, page: Page) -> bool:
    """Whether both parts fit a cue, in size and in time."""
    parts = [(tokens[:at], times[:at]), (tokens[at:], times[at:])]
    longest = config_subtitles.SUBTITLE_MAX_DURATION
    return all(not words or (page.fits(cue, words) and said[-1][1] - said[0][0] <= longest) for words, said in parts)


def _price(tokens: list[str], at: int, count: int) -> float:
    """What a break before token ``at`` costs. Before the first one there's no break at all."""
    return (subtitle_breaks.cost(tokens, at - 1) if at else 0.0) + _WORD_PRICE * (count - at)


def _in_place_of(first: dict, whole: dict) -> dict:
    """The one cue starts where the first did, never before its segment, and where that was heard to."""
    heard = {HEARD_START: first[HEARD_START]} if HEARD_START in first else {}
    return {**whole, "start": start_of(first), **heard}
