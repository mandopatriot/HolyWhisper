"""Default cue layout for SRT/VTT, following common professional subtitle rules.

Applied by the writers only when the request leaves the layout to the server (no
``max_line_width``; see ``config_subtitles``). Text is never changed, only distributed.
Scripts written without spaces are broken and measured by ``unspaced_text``:

1. **Cues.** A segment becomes as few cues as fit ``SUBTITLE_MAX_LINES`` lines of
   ``SUBTITLE_MAX_LINE_WIDTH`` characters and, when it carries word timings, as many as keep
   each cue's speech within ``SUBTITLE_MAX_DURATION``. Where to break is chosen over the
   whole segment (:func:`_best_chunks`): evenly filled cues, broken at a sentence end, else a
   clause end, else before a conjunction or preposition, and not right after an article or
   a preposition. Each cue is timed from its words when the segment's words spell its text,
   and from its share of the characters otherwise. With words, the first cue starts at its
   first word, never before the segment (but for a first word that faster-whisper put after a
   pause, see :func:`_start_where_heard`), so earlier timing corrections are never undone: a
   decoder segment that begins on noise before the speech no longer shows its text seconds
   early. The last cue keeps the segment's end, so the text stays up as long as before (ending
   it at the last word made one cue in four shorter than 1.2 s). Without words, the first cue
   keeps the segment's start as well. A long pause in a segment counts as speech here: it gets
   its break, but the words around it are cut into more cues than they need. The neighbours
   that belong together are joined again afterwards where one of the two is a word or two or is
   said in under ``SUBTITLE_MIN_DURATION`` (:func:`_whole_again`). Counting without the pause
   would move the other breaks too, and lines would start later.
2. **Lines.** A cue that does not fit one line is broken into two of balanced length, at the
   best break available, slightly bottom-heavy (:func:`_line_break`).
3. **Times** (``subtitle_times``). Cues are sorted by start, and a cue that repeats the one before it within
   0.1 s (a split decoder loop) is dropped. A cue is held to ``SUBTITLE_MIN_DURATION``
   and to ``SUBTITLE_MAX_CPS`` characters per second where the next cue allows, never lasts
   longer than ``SUBTITLE_MAX_DURATION``, and ends ``SUBTITLE_MIN_GAP`` before the next one
   starts.

Three more rules are on as well. ``SUBTITLE_READABILITY`` names the ones to keep, or is ``off``:

- ``pauses``: a pause of up to 0.5 s before the next cue's gap is closed, so the text doesn't
  blink off between two lines. No start moves.
- ``hold``: a cue is held to 1.2 times ``SUBTITLE_MIN_DURATION`` and to 0.3 s after its last word, where
  the next cue allows. Which cues are joined doesn't change.
- ``fragments``: a cue the next one leaves under 0.4 s is joined with it also when that one has two
  lines, if both fit two lines as one text. The next one's text then comes up to 0.5 s early.

What ``pauses`` and ``hold`` add stops before the next speech the detector heard (``speech_starts``).
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Iterator, Sequence

from modules.core import config_subtitles, config_sung, unspaced_text
from modules.core.subtitle_times import CLOSED_PAUSE_SEC, LAST_WORD_END, MIN_CUE_SEC, is_on, settle, span, start_of

_SENTENCE_END = (".", "?", "!", "…", '."', '?"', '!"', "。", "？", "！", "。」", "？」", "！」", "。』", "។", "။")
_CLAUSE_END = (",", ";", ":", "—", "–", '",', "、", "，", "；", "：", "၊")
#: Words a new phrase usually starts with; breaking just before one keeps the phrase whole.
_PHRASE_STARTERS = frozenset(
    "and but or nor so because although though while when whenever where if unless until "
    "before after since that which who whom whose what how why to in on at for with from "
    "into onto about than then".split()
)
#: Not a phrase starter: "of" binds to the noun before it ("one of", "a manor of yours").
#: Words a line or cue should not end on: they belong with what follows.
_WEAK_ENDINGS = frozenset(
    "a an the my your his her its our their this these those some any no every each "
    "to of in on at for with from into by as and or but nor if i i'm i'll i've i'd "
    "you're we're they're he's she's it's not very".split()
)
#: A full stop that ends an abbreviation, not a sentence: "U.S.", "Mr.", "Dr.", "etc.".
_ABBREVIATION = re.compile(r"^(?:[A-Za-z]\.){2,}$|^(?:mr|mrs|ms|dr|st|jr|sr|vs|etc|mt|lt|sgt|capt|gen|col)\.$", re.IGNORECASE)
_BREAK_COST = {"sentence": 0.0, "clause": 1.0, "phrase": 2.0, "other": 4.0, "compound": 5.0, "inside": 8.0}
_WEAK_ENDING_COST = 4.0
#: How much uneven cue lengths cost against a poorer break: a squared relative deviation.
_FILL_WEIGHT = 6.0
#: Per second of word-timed speech over the maximum cue duration.
_OVERLONG_WEIGHT = 10.0
_LINE_BALANCE_WEIGHT = 6.0
#: A top-heavy two-line cue costs this much more than the bottom-heavy one.
_TOP_HEAVY_COST = 0.5
#: ``fragments`` joins a cue left with less time than this: it's gone before it can be read.
_FRAGMENT_SEC = 0.4
#: Narrowest line the sung notes may leave for the text.
_MIN_LINE_WIDTH = 10
#: The note the writers put either side of a cue flagged ``sung`` (config_sung.SUNG_LINES_MARKS).
SUNG_MARK = "\u266a"
#: A cue's key while it's laid out, for the end of the piece before it. A pause elsewhere in the segment had the two cut, and one is small.
_GOES_ON = "goes_on"
#: A segment's key for where it was heard to start (``pipeline/late_first_words.py``, FASTER-WHISPER only). Never in an answer.
HEARD_START = "heard_start"
#: Keys a split cue gets its own value for; words are dropped, the cue's times come from them.
_PER_CUE_KEYS = ("words", "text", "start", "end", HEARD_START)
#: A cue's key for what its text may be broken between, for a join. :func:`lay_out` removes it.
_TOKENS = "layout_tokens"
_STRIP = "\"'.,;:!?…—–()[]"


def lay_out(segments: list[dict], *, max_line_width: int, max_lines: int, speech_starts: Sequence[float] = ()) -> list[dict]:
    """The segments as cues: split to fit, broken into lines, readable, in order, never touching.

    ``speech_starts`` are the seconds, in order, at which the speech detector heard somebody start to speak.
    """
    ordered = sorted(segments, key=start_of)
    cues = [cue for segment in ordered for cue in _split(segment, max_line_width, max_lines)]
    cues = _without_stacked_repeats(sorted(cues, key=start_of))
    if max_lines >= 2:
        cues = _merge_short(cues, max_line_width)
    cues = _whole_again(cues, max_line_width, max_lines)
    settle(cues, speech_starts)
    _start_where_heard(cues)
    for cue in cues:
        cue.pop(_TOKENS, None)
    return cues


def _start_where_heard(cues: list[dict]) -> None:
    """Move the start of a cue with a ``HEARD_START`` back to it, not into the cue before nor past the maximum duration. No end moves."""
    free = 0.0
    for cue in cues:
        start, end = span(cue)
        if HEARD_START in cue:
            earliest = max(cue.pop(HEARD_START), free, end - config_subtitles.SUBTITLE_MAX_DURATION)
            cue["start"] = min(start, round(earliest, 3))
        free = end + config_subtitles.SUBTITLE_MIN_GAP


def _without_stacked_repeats(cues: list[dict]) -> list[dict]:
    """``cues`` without a cue that repeats the one before it within 0.1 s.

    A decoder loop that got past post-processing is one long segment of a repeated phrase;
    split by character share, it becomes a stack of identical cues within a few
    milliseconds of each other (on the A380, 14 cues of "you love her, you love her" at
    58:44.119). Only the first is kept.
    """
    kept: list[dict] = []
    for cue in cues:
        if kept and start_of(cue) - start_of(kept[-1]) < MIN_CUE_SEC and _cue_key(cue) == _cue_key(kept[-1]):
            continue
        kept.append(cue)
    return kept


def _cue_key(cue: dict) -> tuple:
    """Text ignoring case and punctuation, and sung or spoken; symbol-only text (♪) as written."""
    text = str(cue.get("text") or "")
    folded = " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())
    return (bool(cue.get("sung")), folded or text.strip())


def _merge_short(cues: list[dict], max_line_width: int) -> list[dict]:
    """Join a one-line cue the next cue leaves no time for with that cue, a line each.

    A line that starts less than ``SUBTITLE_MIN_DURATION`` (plus the gap) after the one
    before it cannot be held long enough to read; shown together as a two-line cue, both get
    the time. Only one-line cues are joined, and only when the pair lasts at most
    ``SUBTITLE_MAX_DURATION``, so a joined cue never needs a line split of its own. With
    ``fragments``, a cue left under ``_FRAGMENT_SEC`` is joined with a two-line one as well.
    """
    merged: list[dict] = []
    for cue in cues:
        if merged and not _has_room(merged, cue) and _can_merge(merged[-1], cue, max_line_width):
            merged[-1] = _joined(merged[-1], cue, max_line_width)
        else:
            merged.append(cue)
    return merged


def _has_room(merged: list[dict], cue: dict) -> bool:
    """Whether the last cue has its minimum before ``cue`` once it starts where it was heard, after the cue before it."""
    first = merged[-1]
    if HEARD_START not in first:
        return False
    free = span(merged[-2])[1] + config_subtitles.SUBTITLE_MIN_GAP if merged[1:] else 0.0
    start = min(start_of(first), max(first[HEARD_START], free))
    return start_of(cue) - config_subtitles.SUBTITLE_MIN_GAP - start >= config_subtitles.SUBTITLE_MIN_DURATION


def _whole_again(cues: list[dict], max_line_width: int, max_lines: int) -> list[dict]:
    """Join the marked cues (:func:`_mark_going_on`) with the one before, from left to right, where the two fit one cue.

    A cue here only ever takes on the text after it, so no text comes later than without this step.
    """
    whole: list[dict] = []
    for cue in cues:
        joined = _as_one(whole[-1], cue, max_line_width, max_lines) if whole and _is_next_piece(whole[-1], cue) else None
        if joined:
            whole[-1] = joined
        else:
            whole.append(cue)
    return whole


def _is_next_piece(first: dict, second: dict) -> bool:
    """Whether ``second`` is marked and ``first`` ends with the piece before it, not with a line of an overlapping segment."""
    return second.pop(_GOES_ON, None) == span(first)[1]


def _as_one(first: dict, second: dict, max_line_width: int, max_lines: int) -> dict | None:
    """The two broken into lines as one text, or ``None`` if it's too long for a cue."""
    joined = _joined(first, second, max_line_width)
    tokens = first.get(_TOKENS, []) + second.get(_TOKENS, [])  # not chained: a space between two pieces of one text stays
    max_line_width = _width_for(joined, max_line_width)
    too_long = joined[LAST_WORD_END] - start_of(joined) > config_subtitles.SUBTITLE_MAX_DURATION
    if too_long or not _fits(tokens, max_line_width, max_lines):
        return None
    return {**joined, **_text_of(tokens, max_line_width, max_lines)}


def _can_merge(first: dict, second: dict, max_line_width: int) -> bool:
    """Squeezed, short enough together, both sung or both spoken, and few enough lines."""
    together = span(second)[1] - start_of(first)
    short = _room(first, second) < config_subtitles.SUBTITLE_MIN_DURATION and together <= config_subtitles.SUBTITLE_MAX_DURATION
    return short and _both_sung_or_spoken(first, second) and _fit_together(first, second, _width_for(first, max_line_width))


def _room(first: dict, second: dict) -> float:
    """The longest ``first`` can be shown before ``second``."""
    return start_of(second) - config_subtitles.SUBTITLE_MIN_GAP - start_of(first)


def _fit_together(first: dict, second: dict, max_line_width: int) -> bool:
    """One line each, or, with ``fragments``, two lines as one text when ``first`` is gone before it can be read."""
    if _is_one_line(first, max_line_width) and _is_one_line(second, max_line_width):
        return True
    return is_on("fragments") and _room(first, second) < _FRAGMENT_SEC and _fit_two_lines(first, second, max_line_width)


def _both_sung_or_spoken(first: dict, second: dict) -> bool:
    """Both sung or both spoken: a joined cue has one pair of notes."""
    return bool(first.get("sung")) == bool(second.get("sung"))


def _is_one_line(cue: dict, max_line_width: int) -> bool:
    return "\n" not in _text(cue) and unspaced_text.width(_text(cue)) <= max_line_width


def _fit_two_lines(first: dict, second: dict, max_line_width: int) -> bool:
    lines = _on_lines(first, second, max_line_width).split("\n")
    return len(lines) <= 2 and all(unspaced_text.width(line) <= max_line_width for line in lines)


def _text(cue: dict) -> str:
    return str(cue.get("text") or "")


def _joined(first: dict, second: dict, max_line_width: int) -> dict:
    joined = {key: value for key, value in first.items() if key != "words"}
    text = _on_lines(first, second, _width_for(first, max_line_width))
    joined.update({"text": text, "end": max(span(first)[1], span(second)[1]), _TOKENS: _tokens_of_both(first, second)})
    joined[LAST_WORD_END] = second.get(LAST_WORD_END, span(second)[1])
    return joined


def _on_lines(first: dict, second: dict, max_line_width: int) -> str:
    """A line each. When one of them has two lines already, or goes on inside a Japanese text, the two are broken again as one."""
    goes_on = any(not unspaced_text.gap(token) for token in second.get(_TOKENS, [])[:1])
    if goes_on or "\n" in _text(first) + _text(second):
        return _format_lines(_tokens_of_both(first, second), max_line_width, 2)
    return f"{_text(first)}\n{_text(second)}"


def _tokens_of_both(first: dict, second: dict) -> list[str]:
    return unspaced_text.chain(first.get(_TOKENS, []), second.get(_TOKENS, []))


def wrap_lines(words: list[str], max_line_width: int, measure=unspaced_text.width) -> list[str]:
    """Greedy word wrap, also behind ``subtitles.wrap_text``; a long word gets its own line."""
    return [unspaced_text.join(line) for line in _wrapped(words, max_line_width, measure)]


def _wrapped(words: list[str], max_line_width: int, measure) -> list[list[str]]:
    lines: list[list[str]] = []
    used = 0.0
    for word in words:
        needed = unspaced_text.gap(word) + measure(word)
        if lines and used + needed <= max_line_width:
            lines[-1].append(word)
            used += needed
        else:
            lines.append([word])
            used = measure(word)
    return lines


def _fits(words: list[str], max_line_width: int, max_lines: int) -> bool:
    return len(_wrapped(words, max_line_width, unspaced_text.width)) <= max_lines


# --- cues ---------------------------------------------------------------------------------


def _split(segment: dict, max_line_width: int, max_lines: int) -> list[dict]:
    text = str(segment.get("text") or "")
    if not text.strip():
        return [dict(segment)]
    max_line_width = _width_for(segment, max_line_width)
    tokens, word_times = _tokens(segment, text, max_line_width)
    chunks = _best_chunks(tokens, word_times, max_line_width, max_lines)
    if len(chunks) == 1:
        return [{**segment, **_word_span(segment, word_times), **_text_of(tokens, max_line_width, max_lines)}]
    shared = _shared_fields(segment)
    bounds = _chunk_times(segment, tokens, chunks, word_times)
    cues = [
        {**shared, "start": start, "end": end, **_text_of(_through(tokens, first, last), max_line_width, max_lines)}
        for (first, last), (start, end) in zip(chunks, bounds)
    ]
    cues[0].update(_heard_start(segment))
    cues[-1].update(_last_word_end(word_times))
    _mark_going_on(cues, chunks, tokens, word_times)
    return cues


def _text_of(tokens: list[str], max_line_width: int, max_lines: int) -> dict:
    return {"text": _format_lines(tokens, max_line_width, max_lines), _TOKENS: tokens}


def _tokens(segment: dict, text: str, max_line_width: int) -> tuple[list[str], list[tuple[float, float]] | None]:
    """What the text may be broken between, and the times of each where the segment's words give them."""
    if unspaced_text.applies(text):
        return unspaced_text.split(text, max_line_width, words=_spoken_words(segment))
    return text.split(), _word_times(segment, text.split())


def _mark_going_on(cues: list[dict], chunks: list[tuple[int, int]], tokens: list[str], word_times) -> None:
    """Mark the cues to join with the one before: one of the two is small, and the sentence goes on without a long pause."""
    small = _small_ones(chunks, word_times)
    for before, cue, (first, _), pair in zip(cues, cues[1:], chunks[1:], zip(small, small[1:])):
        goes_on = _break_kind(tokens[first - 1], tokens[first]) != "sentence"
        if goes_on and any(pair) and _pause_before(word_times, first) <= CLOSED_PAUSE_SEC:
            cue[_GOES_ON] = span(before)[1]


def _small_ones(chunks: list[tuple[int, int]], word_times) -> list[bool]:
    """Whether each chunk is one or two words, or said in under ``SUBTITLE_MIN_DURATION``. Empty without a long pause in the segment.

    In a text without spaces a word is what stands between two possible breaks, in Japanese one to three characters as a rule.
    """
    if not _has_long_pause(word_times):
        return []
    shortest = config_subtitles.SUBTITLE_MIN_DURATION
    return [last - first < 2 or word_times[last][1] - word_times[first][0] < shortest for first, last in chunks]


def _has_long_pause(word_times) -> bool:
    """A pause between two words, or one inside a word: its own time is more than a cue may last."""
    if not word_times:
        return False
    between = any(_pause_before(word_times, index) > CLOSED_PAUSE_SEC for index in range(1, len(word_times)))
    return between or any(end - start > config_subtitles.SUBTITLE_MAX_DURATION for start, end in word_times)


def _pause_before(word_times: list[tuple[float, float]], index: int) -> float:
    return word_times[index][0] - word_times[index - 1][1]


def _width_for(cue: dict, max_line_width: int) -> int:
    """Line width left for the text once the writer's sung notes are counted."""
    notes = len(f"{SUNG_MARK}  {SUNG_MARK}") if cue.get("sung") and config_sung.SUNG_LINES_MARKS else 0
    return max(max_line_width - notes, _MIN_LINE_WIDTH)


def _shared_fields(segment: dict) -> dict:
    """What every cue split from ``segment`` inherits: everything but its own text, times and words."""
    return {key: value for key, value in segment.items() if key not in _PER_CUE_KEYS}


def _cue_count(tokens: list[str], word_times, max_line_width: int, max_lines: int) -> int:
    """Fewest cues that fit, raised to keep word-timed speech within the maximum duration."""
    by_size = len(_greedy_chunks(tokens, max_line_width, max_lines))
    if not word_times:
        return by_size
    spoken = word_times[-1][1] - word_times[0][0]
    by_time = math.ceil(spoken / config_subtitles.SUBTITLE_MAX_DURATION)
    return min(max(by_size, by_time), len(tokens))


def _greedy_chunks(tokens: list[str], max_line_width: int, max_lines: int) -> list[tuple[int, int]]:
    chunks = []
    first = 0
    while first < len(tokens):
        last = first
        while last + 1 < len(tokens) and _fits(_through(tokens, first, last + 1), max_line_width, max_lines):
            last += 1
        chunks.append((first, last))
        first = last + 1
    return chunks


def _best_chunks(tokens: list[str], word_times, max_line_width: int, max_lines: int) -> list[tuple[int, int]]:
    """Token ranges ``(first, last)``, one per cue, chosen at the lowest total cost.

    Dynamic programming over break positions for a fixed number of cues: each cue must fit,
    and costs its deviation from an even share of the characters, how good the break after
    it is, and any word-timed speech over the maximum duration.
    """
    count = _cue_count(tokens, word_times, max_line_width, max_lines)
    if count == 1:
        return [(0, len(tokens) - 1)]
    context = _ChunkContext(tokens, word_times, max_line_width, max_lines, _text_len(tokens) / count)
    return _search(context, count) or _greedy_chunks(tokens, max_line_width, max_lines)


class _ChunkContext:
    """What every candidate cue is judged against, for one segment."""

    def __init__(self, tokens, word_times, max_line_width, max_lines, target):
        self.tokens = tokens
        self.word_times = word_times
        self.max_line_width = max_line_width
        self.max_lines = max_lines
        self.target = max(target, 1.0)
        # The joined text also holds a space where each line break will go. A word longer
        # than a line takes a line of its own and can push a fitting cue past that count, so
        # a segment with one is searched without the bound.
        longest = max((unspaced_text.width(token) for token in tokens), default=0)
        self.capacity = max_line_width * max_lines + max_lines - 1 if longest <= max_line_width else math.inf
        self.cost = functools.cache(self._cost)  # a cue costs the same whatever its place
        self.offsets = [0]
        for token in tokens:
            self.offsets.append(self.offsets[-1] + unspaced_text.width(token) + unspaced_text.gap(token))

    def too_long(self, first: int, last: int) -> bool:
        """Whether tokens ``first``..``last`` hold more characters than any cue can, a long word aside."""
        return first < last and self.offsets[last + 1] - self.offsets[first] - 1 > self.capacity

    def _cost(self, first: int, last: int) -> float | None:
        """Cost of a cue holding tokens ``first``..``last``, or ``None`` if it does not fit."""
        words = _through(self.tokens, first, last)
        if not _fits(words, self.max_line_width, self.max_lines):
            return None
        fill = ((_text_len(words) - self.target) / self.target) ** 2 * _FILL_WEIGHT
        return fill + self.overlong(first, last) + _break_cost(self.tokens, last)

    def overlong(self, first: int, last: int) -> float:
        """Cost of word-timed speech in tokens ``first``..``last`` beyond the maximum cue duration."""
        if not self.word_times:
            return 0.0
        spoken = self.word_times[last][1] - self.word_times[first][0]
        return max(0.0, spoken - config_subtitles.SUBTITLE_MAX_DURATION) * _OVERLONG_WEIGHT


def _search(context: _ChunkContext, count: int) -> list[tuple[int, int]] | None:
    """Exactly ``count`` cues covering every token, at the lowest summed cost."""
    size = len(context.tokens)
    # best[(end, cues)] = (cost, start of the last cue) for tokens[:end] split into ``cues``.
    best: dict[tuple[int, int], tuple[float, int]] = {(0, 0): (0.0, 0)}
    for cues in range(1, count + 1):
        for end in range(cues if cues < count else size, size + 1):  # the last cue ends the segment
            _relax(context, best, cues, end)
    return _backtrack(best, size, count)


def _relax(context: _ChunkContext, best: dict, cues: int, end: int) -> None:
    # Walk starts backwards and stop once the cue holds more characters than any cue can:
    # each end then tries at most a cue's worth of starts, not every earlier token.
    for start in range(end - 1, cues - 2, -1):
        if context.too_long(start, end - 1):
            break
        _try(context, best, (start, end, cues))


def _try(context: _ChunkContext, best: dict, candidate: tuple[int, int, int]) -> None:
    """Keep cue ``start``..``end - 1`` as the last of ``cues`` cues if it lowers the cost."""
    start, end, cues = candidate
    previous = best.get((start, cues - 1))
    cost = context.cost(start, end - 1) if previous else None
    if cost is not None and previous[0] + cost < best.get((end, cues), (math.inf, 0))[0]:
        best[(end, cues)] = (previous[0] + cost, start)


def _backtrack(best: dict, size: int, count: int) -> list[tuple[int, int]] | None:
    if (size, count) not in best:
        return None
    chunks = []
    end = size
    for cues in range(count, 0, -1):
        start = best[(end, cues)][1]
        chunks.append((start, end - 1))
        end = start
    return chunks[::-1]


def _break_cost(tokens: list[str], last: int) -> float:
    """How good a break after token ``last`` is; the end of the segment is a free break."""
    if last >= len(tokens) - 1:
        return 0.0
    word = tokens[last]
    kind = _break_kind(word, tokens[last + 1])
    # A sentence end is never a weak ending, even when the word is one ("No.", "Not this.").
    weak = _WEAK_ENDING_COST if kind != "sentence" and word.lower().strip(_STRIP) in _WEAK_ENDINGS else 0.0
    return _BREAK_COST[kind] + weak


def _break_kind(word: str, following: str) -> str:
    if word.endswith(_SENTENCE_END) and not _ABBREVIATION.match(word):
        return "sentence"
    if word.endswith(_CLAUSE_END):
        return "clause"
    if following.lower().strip(_STRIP) in _PHRASE_STARTERS:
        return "phrase"
    return unspaced_text.break_kind(word, following)


# --- lines --------------------------------------------------------------------------------


def _format_lines(words: list[str], max_line_width: int, max_lines: int) -> str:
    """The cue's text with its line breaks: one line if it fits, else balanced lines."""
    text = unspaced_text.join(words)
    if unspaced_text.width(text) <= max_line_width or len(words) < 2:
        return text
    split = _line_break(words, max_line_width) if max_lines == 2 else None
    if split is None:
        return "\n".join(wrap_lines(words, max_line_width))
    return unspaced_text.join(words[:split]) + "\n" + unspaced_text.join(words[split:])


def _line_break(words: list[str], max_line_width: int) -> int | None:
    """Index of the first word on line two, for the best-balanced two-line split that fits."""
    costs = [(_line_cost(words, index, max_line_width), index) for index in range(1, len(words))]
    fitting = [(cost, index) for cost, index in costs if cost is not None]
    return min(fitting)[1] if fitting else None


def _line_cost(words: list[str], index: int, max_line_width: int) -> float | None:
    top = _text_len(words[:index])
    bottom = _text_len(words[index:])
    if max(top, bottom) > max_line_width:
        return None
    balance = abs(top - bottom) / max_line_width * _LINE_BALANCE_WEIGHT
    heavy = _TOP_HEAVY_COST if top > bottom else 0.0
    return balance + heavy + _break_cost(words, index - 1)


# --- times --------------------------------------------------------------------------------


def _chunk_times(segment: dict, tokens: list[str], chunks: list[tuple[int, int]], word_times) -> list[tuple[float, float]]:
    start, end = span(segment)
    token_times = word_times or _char_share_times(tokens, start, end)
    bounds = [[token_times[first][0], token_times[last][1]] for first, last in chunks]
    if word_times:  # every cue inside the segment; the last keeps its end
        bounds = [[min(max(start, a), end), min(max(start, b), end)] for a, b in bounds]
        bounds[-1][1] = end
    else:
        bounds[0][0], bounds[-1][1] = start, end
    return _in_order(bounds)


def _word_span(segment: dict, word_times) -> dict:
    """A one-cue segment's times: from its first word (never before the segment) to the segment's end."""
    if not word_times:
        return {}
    start, end = span(segment)
    first = min(max(start, word_times[0][0]), end)
    return {"start": first, "end": end, **_last_word_end(word_times)}


def _heard_start(segment: dict) -> dict:
    """The segment's ``HEARD_START`` for the cue that has its first word."""
    return {HEARD_START: segment[HEARD_START]} if HEARD_START in segment else {}


def _last_word_end(word_times) -> dict:
    """The end of the segment's last word, for the cue that has it. That cue ends with the segment."""
    return {LAST_WORD_END: word_times[-1][1]} if word_times else {}


def _in_order(bounds: list[list[float]]) -> list[tuple[float, float]]:
    """Word times can step back across a re-decoded boundary; keep cues in order."""
    for index in range(1, len(bounds)):
        bounds[index][0] = max(bounds[index][0], bounds[index - 1][0])
    return [(round(a, 3), round(max(a, b), 3)) for a, b in bounds]


def _char_share_times(tokens: list[str], start: float, end: float) -> list[tuple[float, float]]:
    """Per-token times spread over the segment by character count, for segments without words."""
    total = sum(len(token) + unspaced_text.gap(token) for token in tokens)
    times = []
    elapsed = 0
    for token in tokens:
        token_start = start + (end - start) * elapsed / total
        elapsed += len(token) + unspaced_text.gap(token)
        times.append((token_start, start + (end - start) * elapsed / total))
    return times


def _word_times(segment: dict, tokens: list[str]) -> list[tuple[float, float]] | None:
    """Per-token ``(start, end)`` from the segment's words, if they spell the same tokens.

    Whisper gives "so-called", "50%" and "10:30" as several words, so a token takes as many
    as it needs, from the first one's start to the last one's end.
    """
    pieces = iter(_spoken_words(segment))
    try:
        times = [_token_time(token, pieces) for token in tokens]
    except (KeyError, TypeError, ValueError):
        return None
    return times if next(pieces, None) is None else None


def _token_time(token: str, pieces: Iterator[dict]) -> tuple[float, float]:
    """The time of the next ``pieces`` that spell ``token``; ``ValueError`` if they don't."""
    first = last = next(pieces, {"word": ""})
    spelled = str(first["word"]).strip()
    while spelled != token:
        last = next(pieces, None)
        if last is None or not token.startswith(spelled):
            raise ValueError(token)
        spelled += str(last["word"]).strip()
    return float(first["start"]), float(last["end"])


def _spoken_words(segment: dict) -> list[dict]:
    return [word for word in segment.get("words") or [] if str(word.get("word") or "").strip()]


# --- helpers ------------------------------------------------------------------------------


def _through(tokens: list[str], first: int, last: int) -> list[str]:
    """Tokens ``first`` to ``last``, both included."""
    stop = last + 1
    return tokens[first:stop]


def _text_len(tokens: list[str]) -> int:
    return sum(map(unspaced_text.width, tokens)) + sum(map(unspaced_text.gap, tokens[1:]))
