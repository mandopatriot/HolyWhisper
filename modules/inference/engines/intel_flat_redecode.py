"""Decode a lowercase stream again: INTEL-WHISPER output that ran on with no capitals or punctuation.

OpenVINO GenAI decodes every 30 s window from a fresh decoder state. A window that starts in the
middle of a sentence often comes out as one lowercase stream with no punctuation, the lines of
several speakers run together ("only dead men keep secrets you taught me that son fury").

After each chunk's ``generate()``, three or more such segments in a row (``INTEL_FLAT_REDECODE``,
on by default) are decoded again as their own clip, starting one segment earlier so the clip begins
on a sentence, with a short punctuated style text added to ``hotwords`` (after any hotwords already
set). GenAI passes hotwords to every window. The re-decode replaces the stream only when it has
capitals and sentence punctuation, keeps at least 80% of the stream's words, repeats no line three
times, and repeats no three words in a row of the style text that the original didn't have
(Whisper can echo its prompt).
Otherwise the original stays, as it does when the re-decode fails, when the stream ends on a
segment with no end time, or before an auto-detected language is fixed. Measured in
docs/TUNING.md ("Lowercase streams").

With ``INTEL_FLAT_REDECODE_SHORT`` (off by default) and word times, a segment of one or two words
("upstairs", "of course") belongs to the stream around it, as long as two segments have three words or
more. A stream found only this way keeps its own words and times, and takes nothing but the
capitals and punctuation of the re-decode (flat_dress).

With ``FLAT_REDECODE_KEEP_WORDS`` (off by default) any stream whose re-decode doesn't pass takes them
that way. A re-decode that is a single long segment, or has no word times, doesn't pass then.
"""

import itertools
import logging
import re
from collections import Counter
from types import SimpleNamespace
from typing import Any, Callable, Iterator, List, NamedTuple, Optional

from modules.core import config_intel
from modules.inference.engines import flat_dress, intel_beam

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
#: The style text given as hotwords: short, punctuated, mixed case, no names.
STYLE_TEXT = "Yes. What's that? I don't know, sir!"
MIN_SEGMENTS = 3
MIN_WORDS = 3
#: So many segments of a stream need MIN_WORDS words: a few "mm-hmm" in a row are no sentence.
MIN_LONG_SEGMENTS = 2
MAX_SPAN_SEC = 45.0
MIN_OVERLAP = 0.8
MAX_REPEATS = 2
#: A re-decode that is one segment this long, where the original had several, doesn't replace it.
ONE_SEGMENT_SEC = 10.0
#: A re-decode with fewer of the stream's words than this, in their order, gives no capitals either.
MIN_SHARED = 0.5
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_SENTENCE = re.compile(r"[.,!?;:]")


def words(text: Any) -> List[str]:
    """The lower-case words of ``text`` (letters, digits and apostrophes)."""
    return _WORD.findall(str(text or "").lower())


def joined_text(items: List[Any]) -> str:
    """The segments' text joined with spaces."""
    return " ".join(str(item.text) for item in items)


def start_of(item: Any) -> float:
    """A segment's start in seconds."""
    return float(item.start_ts)


def end_of(item: Any) -> float:
    """A segment's end in seconds; an open end (-1) counts as its start."""
    end = float(item.end_ts)
    return end if end >= 0 else start_of(item)


def _open_ended(item: Any) -> bool:
    """GenAI's last segment can come back with no end (-1): the clip would stop where it starts."""
    return float(item.end_ts) < 0


def _has_upper(text: str) -> bool:
    """Any capital, Unicode included ("Éste")."""
    return any(ch.isupper() for ch in text)


def _has_lower(text: str) -> bool:
    return any(ch.islower() for ch in text)


def _is_lowercase(item: Any) -> bool:
    """Lower-case letters, no capital and no sentence punctuation, however short."""
    text = str(item.text or "")
    return _has_lower(text) and not _has_upper(text) and not _SENTENCE.search(text)


def is_flat(item: Any) -> bool:
    """Lower-case letters, no capital, no sentence punctuation, and at least MIN_WORDS words."""
    return _is_lowercase(item) and len(words(item.text)) >= MIN_WORDS


def _closes(chunks: List[Any], first: int, stop: int) -> bool:
    """Whether the lowercase segments ``first`` to ``stop`` - 1 make a stream worth decoding again."""
    span_ok = end_of(chunks[stop - 1]) - start_of(chunks[first]) <= MAX_SPAN_SEC and not _open_ended(chunks[stop - 1])
    enough = stop - first >= MIN_SEGMENTS and sum(map(is_flat, chunks[first:stop])) >= MIN_LONG_SEGMENTS
    return enough and span_ok


def _runs(chunks: List[Any], first: int, stop: int, test: Callable[[Any], bool]) -> Iterator[tuple]:
    """``(first, stop)`` of every row of segments between ``first`` and ``stop`` that pass ``test``."""
    for passed, group in itertools.groupby(range(first, stop), key=lambda index: test(chunks[index])):
        row = list(group)
        if passed:
            yield row[0], row[-1] + 1


def _in_row(chunks: List[Any], first: int, stop: int) -> List[tuple]:
    """The streams in a row of lowercase segments: all of it, or else the parts of it without a short segment."""
    if _closes(chunks, first, stop):
        return [(first, stop)]
    return [run for run in _runs(chunks, first, stop, is_flat) if _closes(chunks, *run)]


def streams(chunks: List[Any], short: bool = False) -> List[tuple]:
    """``(first, stop)`` slices of the segments to decode again: each stream plus the segment before it.

    With ``short``, a segment under MIN_WORDS words belongs to the stream around it.
    """
    rows = _runs(chunks, 0, len(chunks), _is_lowercase if short else is_flat)
    return [(max(0, first - 1), stop) for row in rows for first, stop in _in_row(chunks, *row)]


def _overlap(new_text: str, old_text: str) -> float:
    """Share of the old words the new text keeps, each occurrence counted once (a multiset)."""
    old, new = Counter(words(old_text)), Counter(words(new_text))
    total = sum(old.values())
    return sum((old & new).values()) / total if total else 0.0


def most_repeats(items: List[Any]) -> int:
    """How often the most frequent line occurs among ``items`` (case and punctuation ignored)."""
    counts: dict = {}
    for item in items:
        key = " ".join(words(item.text))
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values(), default=0)


def echoes_style(new_text: str, old_text: str) -> bool:
    """Whether the re-decode repeats three words in a row of the style text that the original didn't."""
    style = words(STYLE_TEXT)
    runs = {" ".join(trio) for trio in zip(style, style[1:], style[2:])}
    new, old = f" {' '.join(words(new_text))} ", f" {' '.join(words(old_text))} "
    return any(f" {run} " in new and f" {run} " not in old for run in runs)


def refusals(new: List[Any], old: List[Any]) -> List[str]:
    """The tests a re-decode fails, in words for a log and without any of its text; none means it may replace the original."""
    text, old_text = joined_text(new), joined_text(old)
    kept = _overlap(text, old_text)
    tests = (
        (_has_upper(text) and bool(_SENTENCE.search(text)), "no capitals or no punctuation"),
        (kept >= MIN_OVERLAP, f"only {kept:.1%} of the words kept"),
        (most_repeats(new) <= MAX_REPEATS, f"a line more than {MAX_REPEATS} times"),
        (not echoes_style(text, old_text), "the style text repeated"),
    )
    return [failed for passed, failed in tests if not passed]


def accepted(new: List[Any], old: List[Any]) -> bool:
    """Capitals and punctuation back, nearly the same words, no loop, and no echo of the style text."""
    return not refusals(new, old)


def lost_its_lines(new: List[Any], length: float, old: List[Any]) -> bool:
    """One segment of ``length`` seconds came back for several: seen on a card as a line of 47 s for 27."""
    return len(new) == 1 < len(old) and length >= ONE_SEGMENT_SEC


def gives_look(new: List[Any], old: List[Any]) -> bool:
    """Whether a re-decode that may not replace the stream can still give its words capitals and punctuation."""
    text, old_text = joined_text(new), joined_text(old)
    written = _has_upper(text) and bool(_SENTENCE.search(text))
    sound = most_repeats(new) <= MAX_REPEATS and not echoes_style(text, old_text)
    return written and sound and flat_dress.shared(old_text, text) >= MIN_SHARED


def dressed_texts(old: List[Any], new: List[Any]) -> List[str]:
    """The old segments' texts with the look of the new ones; a good segment before the stream stays as it is."""
    texts = flat_dress.dress([str(item.text) for item in old], joined_text(new))
    return texts if _is_lowercase(old[0]) else [str(old[0].text), *texts[1:]]


def _shift(item: Any, offset: float) -> Any:
    """A chunk or word moved ``offset`` seconds later (an open end, -1, stays open)."""
    fields = {name: getattr(item, name) for name in ("text", "word", "token_ids") if hasattr(item, name)}
    end = float(item.end_ts)
    return SimpleNamespace(**fields, start_ts=float(item.start_ts) + offset, end_ts=end + offset if end >= 0 else end)


def _shifted(items: Optional[List[Any]], offset: float) -> List[Any]:
    return [_shift(item, offset) for item in items or []]


def with_style(hotwords: Optional[str]) -> str:
    """The style text after any hotwords already set (a request's names, say), so both reach the re-decode."""
    existing = str(hotwords or "").strip()
    return f"{existing} {STYLE_TEXT}" if existing else STYLE_TEXT


def _decode(engine: Any, audio: Any, gen_config: Any, start: float, end: float) -> Any:
    first, stop = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
    previous = getattr(gen_config, "hotwords", None)
    try:
        gen_config.hotwords = with_style(previous)
        return intel_beam.generate(engine, audio[first:stop], gen_config)
    finally:
        gen_config.hotwords = previous


def _swap_words(old: List[Any], new: List[Any], start: float, end: float, lead: float) -> List[Any]:
    """``old`` with those spoken from ``start`` to ``end`` replaced by ``new``, in the order the decoder gave them.

    The decoder times a word up to ``lead`` seconds early, so by its bare time the next line's first word would go and
    the replaced line's first word stay. Sorting would hide a window's second go at a line from ``drop_redecoded_tails``.
    """
    first = max((index + 1 for index, word in enumerate(old) if start_of(word) + lead < start), default=0)
    return _outside(old[:first], start, end, lead) + new + _outside(old[first:], start, end, lead)


def _outside(items: List[Any], start: float, end: float, lead: float) -> List[Any]:
    return [word for word in items if not start <= start_of(word) + lead < end]


def _replace(state: dict, span: tuple, new_result: Any, bounds: tuple, lead: float) -> None:
    first, stop = span[:2]
    state["chunks"][first:stop] = _shifted(getattr(new_result, "chunks", None), bounds[0])
    state["words"] = _swap_words(state["words"], _shifted(getattr(new_result, "words", None), bounds[0]), *bounds, lead)


def _with(item: Any, name: str, text: str) -> Any:
    copy = _shift(item, 0.0)
    setattr(copy, name, text)
    return copy


def _dress(state: dict, span: tuple, new: List[Any], bounds: tuple, lead: float) -> None:
    """The stream keeps its segments, words and times, and takes the look of ``new``."""
    first, stop = span[:2]
    old = state["chunks"][first:stop]
    texts = dressed_texts(old, new)
    state["chunks"][first:stop] = [_with(item, "text", text) for item, text in zip(old, texts)]
    _write_words(state["words"], " ".join(texts), bounds, lead)


def _spoken_in(items: List[Any], bounds: tuple, lead: float) -> List[int]:
    """The places of the words spoken within ``bounds``."""
    return [index for index, word in enumerate(items) if bounds[0] <= start_of(word) + lead < bounds[1]]


def _write_words(items: List[Any], text: str, bounds: tuple, lead: float) -> None:
    """The words spoken within ``bounds`` written as in ``text``, the dressed segments: a good segment's words stay as they are."""
    mine = _spoken_in(items, bounds, lead)
    looks = flat_dress.dress([str(items[index].word) for index in mine], text)
    for index, look in zip(mine, looks):
        items[index] = _with(items[index], "word", look)


def _lost_shape(new_result: Any, old: List[Any], old_words: List[int]) -> bool:
    """One long segment for several, or no word times where the original had them (``old_words``)."""
    untimed = bool(old_words) and not getattr(new_result, "words", None)
    return untimed or lost_its_lines(new_result.chunks or [], end_of(old[-1]) - start_of(old[0]), old)


class Kind(NamedTuple):
    """What a second decode is for. ``accept(new, old)``: it may replace the segments; None, it never does.
    ``look(new, old)``: if it doesn't, the old words may take its capitals and punctuation."""

    label: str
    accept: Optional[Callable[[List[Any], List[Any]], bool]]
    look: Optional[Callable[[List[Any], List[Any]], bool]] = None

    def replaces(self, new: List[Any], old: List[Any], lost_shape: Callable[[], bool]) -> bool:
        """Whether the re-decode takes the segments' place; one that lost their shape doesn't where there is another way."""
        return bool(self.accept and self.accept(new, old)) and not (self.look and lost_shape())

    def dresses(self, new: List[Any], old: List[Any]) -> bool:
        """Whether the old words take its capitals and punctuation."""
        return bool(self.look and self.look(new, old))


def _repair_one(context: tuple, state: dict, span: tuple, kind: Kind) -> None:
    """Decode one span again and swap it in, or its capitals and punctuation, if ``kind`` allows it."""
    engine, audio, gen_config = context
    first, stop = span[:2]
    bounds = span[2:] or (start_of(state["chunks"][first]), end_of(state["chunks"][stop - 1]))
    new_result, lead = _decode(engine, audio, gen_config, *bounds), getattr(engine, "word_lead", 0.0)
    new, old = _shifted(getattr(new_result, "chunks", None), bounds[0]), state["chunks"][first:stop]
    if kind.replaces(new, old, lambda: _lost_shape(new_result, old, _spoken_in(state["words"], bounds, lead))):
        logger.info("[Intel] Re-decoded a %s at %.1f-%.1f s: %d segments -> %d.", kind.label, *bounds, len(old), len(new))
        _replace(state, span, new_result, bounds, lead)
    elif kind.dresses(new, old):
        logger.info("[Intel] Kept the words of a %s at %.1f-%.1f s, with the re-decode's capitals and punctuation.", kind.label, *bounds)
        _dress(state, span, new, bounds, lead)
    else:
        logger.info("[Intel] Kept a %s at %.1f-%.1f s (the re-decode didn't pass).", kind.label, *bounds)


def _repair_safely(context: tuple, state: dict, span: tuple, kind: Kind) -> None:
    """:func:`_repair_one`, keeping the original segments when the extra decode fails: it's a quality pass only."""
    try:
        _repair_one(context, state, span, kind)
    except (RuntimeError, ValueError) as exc:
        logger.warning("[Intel] Kept a %s (the re-decode failed: %s).", kind.label, exc)


def repair_spans(context: tuple, result: Any, spans: List[tuple], kind: tuple) -> Any:
    """``result`` with each ``(first, stop)`` span decoded again; ``kind`` is a :class:`Kind`, or its parts in a tuple.

    A span may carry its own ``(start, end)`` seconds after ``stop``; an empty one (a gap) inserts the re-decode.

    ``context`` is ``(engine, audio, gen_config)``. Shared by the lowercase-stream and loop re-decodes.
    """
    if not spans:
        return result
    state = {"chunks": list(getattr(result, "chunks", None) or []), "words": list(getattr(result, "words", None) or [])}
    for span in reversed(spans):
        _repair_safely(context, state, span, Kind(*kind))
    return _repaired(result, state)


def _to_repair(chunks: List[Any], gen_config: Any) -> List[tuple]:
    """The streams to decode again; none before the request's language is fixed (an auto-detected first chunk)."""
    if not config_intel.INTEL_FLAT_REDECODE or not getattr(gen_config, "language", None):
        return []
    return streams(chunks)


def _only_with_short(chunks: List[Any], found: List[tuple]) -> List[tuple]:
    """The streams that only short segments make long enough, apart from those ``found`` without them."""
    return [span for span in streams(chunks, short=True) if not any(span[0] < stop and first < span[1] for first, stop in found)]


def _short_too(gen_config: Any) -> bool:
    """INTEL_FLAT_REDECODE_SHORT, for a request with word times and a known language."""
    asked = config_intel.INTEL_FLAT_REDECODE and config_intel.INTEL_FLAT_REDECODE_SHORT
    return asked and bool(getattr(gen_config, "word_timestamps", False)) and bool(getattr(gen_config, "language", None))


def _repaired(result: Any, state: dict) -> Any:
    """The repaired result; words stay None when GenAI returned none."""
    kept_words = state["words"] if getattr(result, "words", None) is not None else None
    return SimpleNamespace(chunks=state["chunks"], words=kept_words, language=getattr(result, "language", None))


def repair(engine: Any, audio: Any, gen_config: Any, result: Any) -> Any:
    """``result`` with each lowercase stream decoded again where the re-decode is accepted."""
    chunks, context = list(getattr(result, "chunks", None) or []), (engine, audio, gen_config)
    spans = _to_repair(chunks, gen_config)
    if _short_too(gen_config):
        # The second decode only gives its look here, so no segment comes or goes and ``spans`` still fits.
        only_look = Kind("lowercase stream with short lines", accept=None, look=accepted)
        result = repair_spans(context, result, _only_with_short(chunks, spans), only_look)
    look = gives_look if config_intel.FLAT_REDECODE_KEEP_WORDS else None
    return repair_spans(context, result, spans, Kind("lowercase stream", accepted, look))
