"""Decode a skipped stretch again: INTEL-WHISPER output with next to no words over kept speech.

On an Arc A380 a full-film decode can skip about 30 s of clear dialogue that decodes in full alone
(10 Cloverfield Lane 0:20:18, 3 Men and a Baby 1:03:52). With ``INTEL_HOLE_REDECODE`` on, a stretch
of a chunk's output (a gap, or a segment, joined with its neighbours) with at least HOLE_MIN_SEC of
audio the speech mask kept and under HOLE_MAX_WORDS_PER_SEC words a second is decoded again as its
own clip. It goes in with at least twice the words and three, no line three times and no echo of
the style text. Only where the mask is on: without it a gap may rightly be music. Not for languages
written without spaces, where a whole sentence counts as one word and every line would look sparse.
"""

from typing import Any, List

import numpy as np

from modules.core import config_intel
from modules.inference.engines import intel_flat_redecode as flat

HOLE_MIN_SEC = 8.0
HOLE_MAX_WORDS_PER_SEC = 0.4
UNSPACED = frozenset({"ja", "zh", "yue", "th", "lo", "my", "km"})
_FRAME = int(0.5 * flat.SAMPLE_RATE)


def kept_seconds(audio: Any, start: float, end: float) -> float:
    """Seconds between ``start`` and ``end`` in half-second frames that aren't all zeros (the mask's)."""
    first, last = int(start * flat.SAMPLE_RATE), int(end * flat.SAMPLE_RATE)
    clip = np.asarray(audio[first:last])
    return float(np.count_nonzero(np.any(clip[: len(clip) // _FRAME * _FRAME].reshape(-1, _FRAME) != 0, axis=1))) / 2


def _stretches(chunks: List[Any], total: float) -> List[tuple]:
    """``(first, stop, start, end)`` for every segment and the gaps around them (``first == stop``).

    An open end runs to the next segment's start, the last one's to ``total``. A decode put in place earlier can leave one in the middle.
    """
    out, last = [], 0.0
    for index, (item, following) in enumerate(zip(chunks, [*map(flat.start_of, chunks[1:]), total])):
        end = float(item.end_ts) if float(item.end_ts) >= 0 else following
        out += [(index, index, last, flat.start_of(item)), (index, index + 1, flat.start_of(item), end)]
        last = end
    return out + [(len(chunks), len(chunks), last, total)]


def _sparse(chunks: List[Any], stretch: tuple) -> bool:
    first, stop, start, end = stretch
    return len(flat.words(flat.joined_text(chunks[first:stop]))) < HOLE_MAX_WORDS_PER_SEC * (end - start)


def _join(joined: List[tuple], stretch: tuple) -> None:
    """Add ``stretch``, merged into the last one when they touch (a sparse segment and the gap beside it)."""
    first, stop, start, end = stretch
    if joined and joined[-1][1] >= first:
        first, start = joined.pop()[0::2]
    joined.append((first, stop, start, end))


def holes(chunks: List[Any], audio: Any) -> List[tuple]:
    """The sparse stretches, neighbours joined, with at least HOLE_MIN_SEC of kept audio."""
    joined: List[tuple] = []
    for stretch in _stretches(chunks, len(audio) / flat.SAMPLE_RATE):
        if _sparse(chunks, stretch):
            _join(joined, stretch)
    return [hole for hole in joined if kept_seconds(audio, hole[2], hole[3]) >= HOLE_MIN_SEC]


def accepted(new: List[Any], old: List[Any]) -> bool:
    """At least twice the words and three, no line three times, and no echo of the style text."""
    text, old_text = flat.joined_text(new), flat.joined_text(old)
    enough = len(flat.words(text)) >= max(2 * len(flat.words(old_text)), flat.MIN_WORDS)
    return enough and flat.most_repeats(new) <= flat.MAX_REPEATS and not flat.echoes_style(text, old_text)


def _countable(gen_config: Any) -> bool:
    """A fixed language whose words can be counted (``<|en|>``, not ``<|ja|>``)."""
    language = str(getattr(gen_config, "language", None) or "").strip("<|>")
    return bool(language) and language not in UNSPACED


def repair(engine: Any, audio: Any, gen_config: Any, result: Any, masked: bool) -> Any:
    """``result`` with each skipped stretch decoded again where accepted; as it was without the mask or a fixed, spaced language."""
    if not (masked and config_intel.INTEL_HOLE_REDECODE and _countable(gen_config)):
        return result
    found = holes(list(getattr(result, "chunks", None) or []), audio)
    return flat.repair_spans((engine, audio, gen_config), result, found, ("skipped stretch", accepted))
