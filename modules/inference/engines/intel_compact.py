"""What the Intel engine decodes: the masked timeline, or the speech regions joined.

The engine used to zero everything outside the padded VAD regions and decode the full
timeline (``mask``). On the A380 that lost words in speech the mask had kept: S01E05 lost
9.3% of the human subtitle's words with the mask against 2.5% without it, while the mask
itself covered only 1.6% of Parakeet's words. The decoder skips speech after long zeroed
gaps.

``compact`` does what faster-whisper does with ``vad_filter``: the padded speech regions are
cut out and joined, the joined signal is decoded, and every segment and word time is
mapped back to the original timeline. The decoder never sees a long silence. Chunks are cut
at region joins, so a chunk never splits a word.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, List

import numpy as np

from modules.core import config_intel
from modules.inference.engines import intel_timing

SAMPLE_RATE = 16000
#: A chunk is cut at the region join closest to the target length within this window, then
#: twice it, the same search the masked timeline uses for its silences.
_JOIN_WINDOWS_SEC = (30.0, 60.0)


@dataclass
class Plan:
    """The audio to decode, where to cut it into chunks, and how to map its times back."""

    audio: np.ndarray
    split_points: List[float]
    table: List[tuple] = field(default_factory=list)

    def to_original(self, segments: Iterable[Any]) -> Iterable[Any]:
        """``segments`` on the original timeline; unchanged when nothing was joined."""
        if not self.table:
            return segments
        return iter_mapped(segments, self.table)


def plan(audio: np.ndarray, padded: list, *, vad_filter: bool, chunk_sec: float, split: Callable, mask: Callable) -> Plan:
    """The decode plan for ``audio`` given the padded speech regions.

    ``split`` is the engine's ``find_split_points`` and ``mask`` its mask function, passed in
    so the masked path stays exactly what it was.
    """
    total = len(audio) / SAMPLE_RATE
    if not (vad_filter and padded):
        return Plan(audio, split(total, padded, chunk_sec))
    if config_intel.INTEL_VAD_MODE != "compact":
        return Plan(mask(audio, padded), split(total, padded, chunk_sec))
    table = offset_table(padded)
    joined = np.concatenate([_samples(audio, original, length) for _, original, length in table])
    return Plan(joined, join_split_points(table, len(joined) / SAMPLE_RATE, chunk_sec), table)


def _samples(audio: np.ndarray, start: float, length: float) -> np.ndarray:
    first = int(round(start * SAMPLE_RATE))
    last = int(round((start + length) * SAMPLE_RATE))
    return audio[first:last]


def offset_table(padded: list) -> List[tuple]:
    """``(compact_start, original_start, length)`` per region, in seconds."""
    table = []
    compact = 0.0
    for region in padded:
        length = max(0.0, float(region["end"]) - float(region["start"]))
        table.append((round(compact, 6), float(region["start"]), length))
        compact += length
    return table


def join_split_points(table: List[tuple], total: float, chunk_sec: float) -> List[float]:
    """Chunk boundaries on the joined timeline, at region joins near ``chunk_sec``."""
    joins = [start for start, _, _ in table[1:]]
    points = [0.0]
    while total - points[-1] > chunk_sec + 10.0:
        points.append(_nearest_join(joins, points[-1], points[-1] + chunk_sec))
    points.append(total)
    return points


def _nearest_join(joins: List[float], after: float, target: float) -> float:
    for window in _JOIN_WINDOWS_SEC:
        near = _joins_within(joins, after, target, window)
        if near:
            return min(near, key=lambda join: abs(join - target))
    return target


def _joins_within(joins: List[float], after: float, target: float, window: float) -> List[float]:
    return [join for join in joins if join > after and abs(join - target) <= window]


def to_original(t: float, table: List[tuple], *, is_end: bool = False) -> float:
    """A joined-timeline time on the original timeline.

    A time exactly on a join belongs to the next region for a start and to the previous
    region for an end, so neither jumps across the removed gap.
    """
    starts = [start for start, _, _ in table]
    index = (bisect.bisect_left(starts, t) if is_end else bisect.bisect_right(starts, t)) - 1
    compact_start, original_start, length = table[max(index, 0)]
    return round(original_start + min(max(t - compact_start, 0.0), length), 3)


def map_segment(segment: Any, table: List[tuple]) -> Any:
    """``segment`` and its words on the original timeline.

    A segment spanning a join would otherwise cover the removed gap; with words, its end is
    its last word's end.
    """
    words = [_map_word(word, table) for word in (getattr(segment, "words", None) or [])] or None
    start = to_original(float(segment.start), table)
    end = _segment_end(to_original(float(segment.end), table, is_end=True), start, words)
    return intel_timing.replace_fields(segment, start=start, end=end, words=words)


def _segment_end(end: float, start: float, words: list | None) -> float:
    if words and float(words[-1].end) > start:
        end = min(end, float(words[-1].end))
    return max(end, start)


def _map_word(word: Any, table: List[tuple]) -> Any:
    start = to_original(float(word.start), table)
    end = to_original(float(word.end), table, is_end=True)
    return intel_timing.replace_fields(word, start=start, end=max(end, start))


def iter_mapped(segments: Iterable[Any], table: List[tuple]) -> Iterator[Any]:
    """Mapped segments, closing the source stream when the consumer stops early."""
    try:
        for segment in segments:
            yield map_segment(segment, table)
    finally:
        close = getattr(segments, "close", None)
        if close:
            close()
