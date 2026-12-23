"""Decode a decoder loop again: INTEL-WHISPER output that repeats one short line over and over.

OpenVINO GenAI sometimes loops inside a window: one short line ("I'm sorry.", "Shaboom and on me
doll") written six or more times in a row, each segment two seconds or less. The repeat filter
later keeps one copy, so the dialogue under the loop is lost.

With ``INTEL_LOOP_REDECODE`` on (the default), such a run is decoded again as its own clip, with
the same short punctuated style text in ``hotwords`` as the lowercase-stream re-decode
(intel_flat_redecode, whose machinery this shares). The re-decode replaces the loop only when
it has more distinct words than the loop, isn't a loop itself (no line more than 3 times, fewer
for short loops), and doesn't echo the style text. Otherwise the original stays, and the repeat
filter collapses it as before. Measured in docs/TUNING.md ("Decoder loops").
"""

from typing import Any, List

from modules.core import config_intel
from modules.inference.engines import intel_flat_redecode as flat
from modules.inference.engines import intel_hole_redecode, intel_twice_redecode

#: Identical segments in a row that make a loop ("Customers." x4 is real shouting).
LOOP_MIN_SEGMENTS = 6
#: The longest a looped segment may be; a longer repeated line is left to the repeat filter.
LOOP_MAX_SEGMENT_SEC = 2.0


def _short(item: Any) -> bool:
    """A closed segment (a real end, not GenAI's open -1) of LOOP_MAX_SEGMENT_SEC or less."""
    end = float(item.end_ts)
    return end >= 0 and 0 <= end - flat.start_of(item) <= LOOP_MAX_SEGMENT_SEC


def _is_loop_step(chunks: List[Any], first: int, index: int) -> bool:
    """Whether segment ``index`` continues the run that starts at ``first``: both short and closed, same words."""
    words = flat.words(chunks[first].text)
    same = flat.words(chunks[index].text) == words
    return bool(words) and same and _short(chunks[first]) and _short(chunks[index])


def loop_spans(chunks: List[Any]) -> List[tuple]:
    """``(first, stop)`` slices of LOOP_MIN_SEGMENTS or more identical short segments in a row."""
    spans, first = [], 0
    for index in range(1, len(chunks) + 1):
        if index < len(chunks) and _is_loop_step(chunks, first, index):
            continue
        if index - first >= LOOP_MIN_SEGMENTS:
            spans.append((first, index))
        first = index
    return spans


def _distinct(items: List[Any]) -> int:
    return len({word for item in items for word in flat.words(item.text)})


def better(new: List[Any], old: List[Any]) -> bool:
    """More distinct words than the loop, and not a loop of its own: no line more than 3 times, fewer for short loops.

    Halving the loop's repeats wasn't enough: on S01E05 a 28-segment loop was replaced by a pair of
    lines repeated 7 times, which the repeat filter then collapsed.
    """
    no_loop = flat.most_repeats(new) < min(len(old) // 2, LOOP_MIN_SEGMENTS // 2 + 1)
    return bool(new) and no_loop and _distinct(new) > _distinct(old)


def accepted(new: List[Any], old: List[Any]) -> bool:
    """:func:`better`, and no echo of the style text."""
    return better(new, old) and not flat.echoes_style(flat.joined_text(new), flat.joined_text(old))


def repair(engine: Any, audio: Any, gen_config: Any, result: Any) -> Any:
    """``result`` with each decoder loop decoded again where the re-decode is accepted.

    None before the request's language is fixed (an auto-detected first chunk), as for lowercase streams.
    """
    if not config_intel.INTEL_LOOP_REDECODE or not getattr(gen_config, "language", None):
        return result
    spans = loop_spans(list(getattr(result, "chunks", None) or []))
    return flat.repair_spans((engine, audio, gen_config), result, spans, ("decoder loop", accepted))


def redecoded(engine: Any, audio: Any, gen_config: Any, result: Any, masked: bool = False) -> Any:
    """A chunk's ``generate()`` result with its scenes written twice, skipped stretches (``masked`` audio only), loops,
    then lowercase streams decoded again."""
    result = intel_twice_redecode.repair(engine, audio, gen_config, result)
    result = intel_hole_redecode.repair(engine, audio, gen_config, result, masked)
    return flat.repair(engine, audio, gen_config, repair(engine, audio, gen_config, result))
