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
"""

import itertools
import logging
import re
from collections import Counter
from types import SimpleNamespace
from typing import Any, List, Optional

from modules.core import config_intel
from modules.inference.engines import intel_beam

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
#: The style text given as hotwords: short, punctuated, mixed case, no names.
STYLE_TEXT = "Yes. What's that? I don't know, sir!"
MIN_SEGMENTS = 3
MIN_WORDS = 3
MAX_SPAN_SEC = 45.0
MIN_OVERLAP = 0.8
MAX_REPEATS = 2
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


def is_flat(item: Any) -> bool:
    """Lower-case letters, no capital, no sentence punctuation, and at least MIN_WORDS words."""
    text = str(item.text or "")
    has_case = _has_lower(text) and not _has_upper(text)
    return has_case and not _SENTENCE.search(text) and len(words(text)) >= MIN_WORDS


def _closes(chunks: List[Any], first: int, stop: int) -> bool:
    """Whether segments ``first`` to ``stop`` - 1 make a stream worth decoding again."""
    span_ok = end_of(chunks[stop - 1]) - start_of(chunks[first]) <= MAX_SPAN_SEC and not _open_ended(chunks[stop - 1])
    return stop - first >= MIN_SEGMENTS and span_ok


def streams(chunks: List[Any]) -> List[tuple]:
    """``(first, stop)`` slices of the segments to decode again: each stream plus the segment before it."""
    found, index = [], 0
    for flat, group in itertools.groupby(chunks, key=is_flat):
        size = len(list(group))
        if flat and _closes(chunks, index, index + size):
            found.append((max(0, index - 1), index + size))
        index += size
    return found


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


def _shortened(state: dict, span: tuple, left: Optional[int], label: str) -> bool:
    """Whether the span could be cut down to its first ``left`` segments (None: it stays whole). The words stay, they aren't its own."""
    first, stop = span[:2]
    if left is None:
        return False
    logger.info("[Intel] Cut a %s at %.1f-%.1f s: %d segments -> %d.", label, *span[2:4], stop - first, left)
    del state["chunks"][first + left : stop]
    return True


def _repair_one(context: tuple, state: dict, span: tuple, kind: tuple) -> None:
    """Decode one span again and swap it in if ``kind``'s test accepts the re-decode."""
    engine, audio, gen_config = context
    label, accept, *left = kind
    first, stop = span[:2]
    start, end = span[2:] or (start_of(state["chunks"][first]), end_of(state["chunks"][stop - 1]))
    new_result = _decode(engine, audio, gen_config, start, end)
    new, old = _shifted(getattr(new_result, "chunks", None), start), state["chunks"][first:stop]
    if not accept(new, old):
        if left and _shortened(state, span, left[0](new), label):
            return
        logger.info("[Intel] Kept a %s at %.1f-%.1f s (the re-decode didn't pass).", label, start, end)
        return
    logger.info("[Intel] Re-decoded a %s at %.1f-%.1f s: %d segments -> %d.", label, start, end, len(old), len(new))
    _replace(state, span, new_result, (start, end), getattr(engine, "word_lead", 0.0))


def _repair_safely(context: tuple, state: dict, span: tuple, kind: tuple) -> None:
    """:func:`_repair_one`, keeping the original segments when the extra decode fails: it's a quality pass only."""
    try:
        _repair_one(context, state, span, kind)
    except (RuntimeError, ValueError) as exc:
        logger.warning("[Intel] Kept a %s (the re-decode failed: %s).", kind[0], exc)


def repair_spans(context: tuple, result: Any, spans: List[tuple], kind: tuple) -> Any:
    """``result`` with each ``(first, stop)`` span decoded again; ``kind`` is ``(label, accept(new, old))``.

    A third entry, ``left(new)``, says how many of a refused span's segments stay (None: all of them).

    A span may carry its own ``(start, end)`` seconds after ``stop``; an empty one (a gap) inserts the re-decode.

    ``context`` is ``(engine, audio, gen_config)``. Shared by the lowercase-stream and loop re-decodes.
    """
    if not spans:
        return result
    state = {"chunks": list(getattr(result, "chunks", None) or []), "words": list(getattr(result, "words", None) or [])}
    for span in reversed(spans):
        _repair_safely(context, state, span, kind)
    return _repaired(result, state)


def _to_repair(chunks: List[Any], gen_config: Any) -> List[tuple]:
    """The streams to decode again; none before the request's language is fixed (an auto-detected first chunk)."""
    if not config_intel.INTEL_FLAT_REDECODE or not getattr(gen_config, "language", None):
        return []
    return streams(chunks)


def _repaired(result: Any, state: dict) -> Any:
    """The repaired result; words stay None when GenAI returned none."""
    kept_words = state["words"] if getattr(result, "words", None) is not None else None
    return SimpleNamespace(chunks=state["chunks"], words=kept_words, language=getattr(result, "language", None))


def repair(engine: Any, audio: Any, gen_config: Any, result: Any) -> Any:
    """``result`` with each lowercase stream decoded again where the re-decode is accepted."""
    spans = _to_repair(list(getattr(result, "chunks", None) or []), gen_config)
    return repair_spans((engine, audio, gen_config), result, spans, ("lowercase stream", accepted))
