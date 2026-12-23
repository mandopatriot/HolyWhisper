"""Decode a window that ran ahead of the speech again: INTEL-WHISPER output that writes a scene twice.

OpenVINO GenAI decodes 30 s windows, and each window starts at the last timestamp of the one before.
Now and then a window writes one line a second, faster than the people speak: in a measured case its
lines were 8 s ahead of the speech after 21 s. Its last timestamp then lies before the speech it has
written already, so the next window hears that speech again and writes it a second time, now on time.
A cut-out pause between the two makes it far more on the film's own times (47 s in one film).

With ``INTEL_TWICE_REDECODE`` on, touching segments whose words come again right after them
(COPY_MIN_WORDS words, in rows of ROW_WORDS or more) are decoded again as their own clip, up to where
the second copy starts and with lines from before the first: the whole-second ones, which are too early
as well, and enough for CLIP_MIN_SEC. The sound decides, if the clip is a good witness: it has to hear
those other lines, up to the last word before the copy, and later than the copy was written. Then it
replaces what it covers. When it says some of the copy's words too, they are really said twice, and
everything stays. So it does when the other lines were on time: then the clip only went quiet too soon.
A clip that ends before those lines are spoken, that fails, or that hears nothing or something else,
changes nothing: a line written twice is better than a line lost.
"""

from difflib import SequenceMatcher
from functools import partial
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

from modules.core import config_intel
from modules.inference.engines import intel_flat_redecode as flat

COPY_MIN_WORDS = 8
#: Of them this many different ones: "I ain't done it" over and over is a decoder loop, not a scene.
COPY_MIN_DISTINCT = 6
ROW_WORDS = 3
#: From the copy's first word on, this share of the words has to come again: the rest goes with it.
COPY_SHARE = 0.8
#: The second copy starts within this many words of the next window's first line.
LEAD_WORDS = 5
#: Lines that were written too early are heard at least this much after the place of the copy that followed them.
LATER_SEC = 1.0
#: Shorter clips mishear: a sung "What time is it? It's time for lunch!" of 2 s came back as "What kind?".
CLIP_MIN_SEC = 10.0
WINDOW_SEC = 30.0
_TOLERANCE_SEC = 0.021


def _touching(chunks: List[Any], index: int) -> bool:
    """Whether segment ``index`` ends where the next one starts."""
    return abs(flat.start_of(chunks[index + 1]) - flat.end_of(chunks[index])) <= _TOLERANCE_SEC


def _whole_seconds(chunk: Any) -> bool:
    """Whether a segment lasts 1.00 s, 2.00 s and so on, as in a window that writes without listening for the times."""
    length = flat.end_of(chunk) - flat.start_of(chunk)
    return round(length) >= 1 and abs(length - round(length)) <= _TOLERANCE_SEC


def _run_start(chunks: List[Any], stop: int, floor: int) -> int:
    """The first segment, from ``floor`` on, of the touching run that ends at ``stop``, at most one window long."""
    first = stop
    while first > floor and _touching(chunks, first - 1) and flat.start_of(chunks[stop]) - flat.start_of(chunks[first - 1]) <= WINDOW_SEC:
        first -= 1
    return first


def _clip_from(chunks: List[Any], floor: int, copy: int, stop: int) -> int:
    """The clip's first segment: before the copy, the whole-second lines, then more up to CLIP_MIN_SEC, not before ``floor``."""
    end, first = flat.start_of(chunks[stop]), copy
    while first > floor and (_whole_seconds(chunks[first - 1]) or end - flat.start_of(chunks[first]) < CLIP_MIN_SEC):
        if end - flat.start_of(chunks[first - 1]) > WINDOW_SEC:
            break
        first -= 1
    return first


def _rows(old: List[str], new: List[str]) -> List[Any]:
    """The rows of ROW_WORDS or more words that both have, in order."""
    return [block for block in SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks() if block.size >= ROW_WORDS]


def _said_in(old: List[str], rows: List[Any]) -> List[str]:
    """The words of ``old`` in the rows."""
    return [old[index] for row in rows for index in range(row.a, row.a + row.size)]


def _is_scene(said: List[str], written: int) -> bool:
    """Enough words, and enough different ones, to be more than a shout or a loop, and most of the words ``written`` from there on."""
    return len(said) >= max(COPY_MIN_WORDS, COPY_SHARE * written) and len(set(said)) >= COPY_MIN_DISTINCT


def _worded(chunks: List[Any], first: int, stop: int) -> List[Tuple[str, int]]:
    """``(word, segment)`` for every word of the segments ``first`` to ``stop``."""
    return [(word, index) for index in range(first, stop) for word in flat.words(chunks[index].text)]


def _lead(worded: List[Tuple[str, int]], start: int) -> List[str]:
    """The words before the word ``start`` in its own segment."""
    return [word for word, index in worded[:start] if index == worded[start][1]]


def _copy_at(chunks: List[Any], first: int, stop: int) -> Optional[Tuple[int, List[str], List[str]]]:
    """``(segment, words, lead)`` of the first copy in the run ``first`` to ``stop``, when the lines from ``stop`` on say it again.

    ``lead`` are the words before it in its own segment."""
    old = _worded(chunks, first, stop)
    length = len(old) + LEAD_WORDS  # in words, and at most as many segments
    end = stop + length
    after = flat.words(flat.joined_text(chunks[stop:end]))[:length]
    spoken = [word for word, _ in old]
    rows = _rows(spoken, after)
    said = _said_in(spoken, rows)
    start = rows[0].a if rows else 0
    if not _is_scene(said, len(old) - start) or rows[0].b > LEAD_WORDS:
        return None
    return old[start][1], said, _lead(old, start)


def copies(chunks: List[Any]) -> List[tuple]:
    """``(first, stop, copy, words, lead)``: the segments to decode again, and :func:`_copy_at` for their first copy."""
    found: List[tuple] = []
    floor = 0
    for stop in range(1, len(chunks)):
        copy = _copy_at(chunks, _run_start(chunks, stop, floor), stop)
        if not copy:
            continue
        if found and copy[0] == floor:  # the second copy comes again itself: one clip for all but the last
            first, _, *copy = found.pop()
        else:
            first = _clip_from(chunks, floor, copy[0], stop)
        found.append((first, stop, *copy))
        floor = stop
    return found


def _says(new: List[Any], words: List[str]) -> bool:
    """Whether the clip has a row of the words."""
    return bool(_rows(words, flat.words(flat.joined_text(new))))


def _word_start(chunk: Any, place: float) -> float:
    """About when the word starts that has the share ``place`` of the line's words before it."""
    return flat.start_of(chunk) + place * (flat.end_of(chunk) - flat.start_of(chunk))


def _hears_later(new: List[Any], before: List[str], written: float) -> bool:
    """Whether the clip has the last words ``before`` the copy, LATER_SEC or more after ``written``, where the copy stood.

    Without those words the clip ended too early, and with them on time it only went quiet: real lines would go both times."""
    heard = [index for _, index in _worded(new, 0, len(new))]
    rows = _rows(before, flat.words(flat.joined_text(new)))
    if not rows or rows[-1].a + rows[-1].size != len(before):
        return False
    last = rows[-1].b + rows[-1].size - 1
    line = heard[last]
    return _word_start(new[line], (last - heard.index(line)) / heard.count(line)) >= written + LATER_SEC


def _accepted(copy: tuple, new: List[Any], _old: List[Any]) -> bool:
    """The clip has the words before the copy as a lowercase re-decode has to, the last ones in any case and later, and not the copy.

    ``copy`` is ``(words, words before it, where it was written)``."""
    words, before, written = copy
    kept = flat.accepted(new, [SimpleNamespace(text=" ".join(before))])
    return kept and _hears_later(new, before, written) and not _says(new, words)


def repair(engine: Any, audio: Any, gen_config: Any, result: Any) -> Any:
    """``result`` without the first copy of a scene written twice; as it was before the request's language is fixed."""
    if not config_intel.INTEL_TWICE_REDECODE or not getattr(gen_config, "language", None):
        return result
    chunks = list(getattr(result, "chunks", None) or [])
    for first, stop, copy, words, lead in reversed(copies(chunks)):
        span = (first, stop, flat.start_of(chunks[first]), flat.start_of(chunks[stop]))
        before = flat.words(flat.joined_text(chunks[first:copy])) + lead
        accept = partial(_accepted, (words, before, flat.start_of(chunks[copy])))
        result = flat.repair_spans((engine, audio, gen_config), result, [span], ("scene written twice", accept))
    return result
