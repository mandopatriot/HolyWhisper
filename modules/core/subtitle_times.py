"""How long each cue of ``subtitle_layout`` stays up. No start moves here, but room is left for one that moves next.

A cue ends with its speech, or later: it's held to ``SUBTITLE_MIN_DURATION`` and to ``SUBTITLE_MAX_CPS``
characters per second. Two rules of ``SUBTITLE_READABILITY`` hold it longer: ``hold`` to 1.2 times the
minimum and to 0.3 s after its last word, and ``pauses`` over a short pause before the next cue. What the
rules add stops ``SUBTITLE_MIN_GAP`` before somebody starts to speak again, where the speech detector's
times are known (``modules/inference/pipeline/speech_starts.py``). Every cue ends that gap before the next
one starts and lasts at most ``SUBTITLE_MAX_DURATION``. For a next cue that was timed late, that is where it was
heard to start (``HEARD_START``): it's worse for a line to come late than for the one before to go off once it's said.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence

from modules.core import config_subtitles, unspaced_text

#: Shortest cue a gap or a cap may leave, so a cue never collapses to nothing.
MIN_CUE_SEC = 0.1
#: A cue's key for the end of its last word, where that isn't the cue's own end. :func:`settle` removes it.
LAST_WORD_END = "last_word_end"
#: A segment's and a cue's key for where it was heard to start (``pipeline/late_first_words.py``). Never in an answer.
HEARD_START = "heard_start"
#: The next cue's heard start leaves a cue at least this long, so it can still be read. On eleven saved answers 30 such cues
#: got shorter, none before its last word ended, and 30 late starts came earlier, by 0.3 s as a rule. Without it six were
#: under 0.8 s, one of them 0.36 s.
_LEFT_BY_HEARD_START_SEC = 0.8
#: ``pauses`` closes a pause of at most this long. In human subtitles 4% of the cues are followed by a
#: pause of 0.12-0.5 s, and in this layout 27%.
CLOSED_PAUSE_SEC = 0.5
#: ``hold`` holds a cue this many times ``SUBTITLE_MIN_DURATION``. In human subtitles 10% of the cues are
#: under 1.2 s, and held to the minimum of 1 s it's 27% in this layout.
_ROOMY_HOLD = 1.2
#: ``hold`` keeps a cue up this long after its last word, which often ends later than its word time says. On
#: ten titles it left 74 of 6,215 cues that go off while their speech goes on, not 221. In human files it's 124 of 6,136.
_TAIL_SEC = 0.3


def settle(cues: list[dict], speech_starts: Sequence[float] = ()) -> None:
    """Set every cue's end. ``speech_starts`` are the seconds, in order, at which speech starts after a silence."""
    gap = config_subtitles.SUBTITLE_MIN_GAP
    start = 0.0
    for cue, following in zip(cues, [*cues[1:], None]):
        start = _will_start(cue, start)  # by now it still says when it was timed
        spoken = cue.pop(LAST_WORD_END, span(cue)[1])
        limit = math.inf if following is None else _will_start(following, max(spoken, start + _LEFT_BY_HEARD_START_SEC) + gap) - gap
        quiet = _next_start(speech_starts, spoken) - gap
        timed = {**cue, "start": start} if limit <= start_of(cue) else cue  # the next one starts with it, but it starts earlier itself
        cue["end"] = round(_settled_end(timed, spoken, quiet, limit), 3)
        start = cue["end"] + gap


def _will_start(cue: dict, earliest: float) -> float:
    """Where ``cue`` will start: where it was heard to, but not before ``earliest``."""
    written, end = span(cue)
    if HEARD_START not in cue:
        return written
    return min(written, max(cue[HEARD_START], end - config_subtitles.SUBTITLE_MAX_DURATION, earliest))  # further back it can't go


def _next_start(speech_starts: Sequence[float], after: float) -> float:
    index = bisect_right(speech_starts, after)
    return speech_starts[index] if index < len(speech_starts) else math.inf


def _settled_end(cue: dict, spoken: float, quiet: float, limit: float) -> float:
    """The cue's end: held to its readable length, then by the rules until ``quiet`` ends, and never past ``limit``."""
    start, end = span(cue)
    if limit <= start:
        # The gap wins over any minimum length; only a cue whose successor starts with it (or
        # within the gap) cannot keep both, and gets a token length instead of none.
        return start + MIN_CUE_SEC
    longest = start + config_subtitles.SUBTITLE_MAX_DURATION
    chars = unspaced_text.width(str(cue.get("text") or "").replace("\n", " "))
    readable = min(max(end, start + config_subtitles.SUBTITLE_MIN_DURATION, start + chars / config_subtitles.SUBTITLE_MAX_CPS), longest)
    held = min(_roomy(readable, start, spoken), longest)
    if limit <= min(held + _closed_pause(), longest):
        held = limit
    return min(max(readable, min(held, quiet)), limit)


def _roomy(end: float, start: float, spoken: float) -> float:
    """``end``, or what ``hold`` makes of it: a fifth over the minimum, and a little after the last word."""
    if not is_on("hold"):
        return end
    return max(end, start + config_subtitles.SUBTITLE_MIN_DURATION * _ROOMY_HOLD, spoken + _TAIL_SEC)


def _closed_pause() -> float:
    """The longest pause before the next cue that is closed: none without ``pauses``."""
    return CLOSED_PAUSE_SEC if is_on("pauses") else 0.0


# --- shared with subtitle_layout ------------------------------------------------------------


def is_on(rule: str) -> bool:
    """Whether ``SUBTITLE_READABILITY`` has this rule on."""
    return rule in config_subtitles.SUBTITLE_READABILITY


def start_of(item: dict) -> float:
    """The start of a cue or segment, 0 without one."""
    return float(item.get("start") or 0.0)


def span(segment: dict) -> tuple[float, float]:
    """The start and end of a cue or segment, the end never before the start."""
    start = start_of(segment)
    return start, max(float(segment.get("end") or start), start)
