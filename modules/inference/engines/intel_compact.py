"""What the Intel engine decodes: the masked timeline, or the speech regions joined.

The engine used to zero everything outside the padded VAD regions and decode the full
timeline (``mask``). On the A380 that lost words in speech the mask had kept: S01E05 lost
9.3% of the human subtitle's words with the mask against 2.5% without it, while the mask
itself covered only 1.6% of Parakeet's words. The decoder skips speech after long zeroed
gaps.

``compact`` does what faster-whisper does with ``vad_filter``: the padded speech regions are
cut out and joined, the joined signal is decoded, and every segment and word time is
mapped back to the original timeline. The decoder never sees a long silence. Chunks are cut
in the silence between regions, so a chunk never splits a word.

By default regions are not butted together: ``INTEL_COMPACT_GAP_SEC`` (0.5 s) of silence
separates them (0 joins them back to back). Back to back,
the decoder had no boundary to put an edge on, and a word or segment it placed a little
before a join mapped to the end of the previous region, tens of seconds early on the
original timeline (S01E05: "I remember" spoken at 815.8 s came out at 756.2 s). In the gap,
a start snaps forward to the next region and an end back to the previous region's end, and
a word never stretches across a gap.

The gap alone did not stop a start landing just before a join. With only a short pause,
Whisper often begins the next segment where the previous one ended, so its start fell in
the last half second of the old region ("Professor Davis", spoken at 1139.2 s, came out at
1085.4 s). A segment or word that starts in the last ``TAIL_SEC`` of a region and runs on
past that region's end therefore starts at the next region instead.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, List

import numpy as np

from modules.core import config_intel
from modules.inference.engines import intel_timing, intel_words

SAMPLE_RATE = 16000
#: A chunk is cut at the region join closest to the target length within this window, then
#: twice it, the same search the masked timeline uses for its silences.
_JOIN_WINDOWS_SEC = (30.0, 60.0)


def gap_sec() -> float:
    """The silence between joined regions, in seconds, rounded to whole samples.

    ``INTEL_COMPACT_GAP_SEC`` is read from the environment at startup. The default 0.5 s is
    enough for the decoder to end a segment and place a timestamp there, and short enough not
    to become the long silence the decoder skips after. Rounded so the offset table and the
    inserted zeros agree exactly.
    """
    return round(config_intel.INTEL_COMPACT_GAP_SEC * SAMPLE_RATE) / SAMPLE_RATE


#: A start this close to its region's end, on a span that runs past that end, belongs to the
#: next region: real speech that short at a region's tail does not continue across a join.
TAIL_SEC = 0.6


@dataclass
class Plan:
    """The audio to decode, where to cut it into chunks, how to map its times back, and whether the speech mask is on."""

    audio: np.ndarray
    split_points: List[float]
    table: List[tuple] = field(default_factory=list)
    masked: bool = False

    def speech_ends(self) -> List[float]:
        """Where each joined region ends on the decoded timeline; empty when nothing was joined."""
        return [round(compact_start + length, 6) for compact_start, _, length in self.table]

    def file_time(self, t: float) -> float:
        """A decoded-timeline time on the file's timeline (unchanged when nothing was joined)."""
        return to_original(t, self.table) if self.table else t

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
        return Plan(mask(audio, padded), split(total, padded, chunk_sec), masked=True)
    table = offset_table(padded)
    joined = np.concatenate(_with_gaps([_samples(audio, original, length) for _, original, length in table], audio.dtype))
    return Plan(joined, join_split_points(table, len(joined) / SAMPLE_RATE, chunk_sec), table, masked=True)


def _samples(audio: np.ndarray, start: float, length: float) -> np.ndarray:
    first = int(round(start * SAMPLE_RATE))
    last = int(round((start + length) * SAMPLE_RATE))
    return audio[first:last]


def _with_gaps(pieces: list, dtype: Any) -> list:
    gap = np.zeros(round(gap_sec() * SAMPLE_RATE), dtype=dtype)
    joined = []
    for index, piece in enumerate(pieces):
        if index:
            joined.append(gap)
        joined.append(piece)
    return joined


def offset_table(padded: list) -> List[tuple]:
    """``(compact_start, original_start, length)`` per region, in seconds, gaps included."""
    table = []
    compact = 0.0
    for region in padded:
        length = max(0.0, float(region["end"]) - float(region["start"]))
        table.append((round(compact, 6), float(region["start"]), length))
        compact += length + gap_sec()
    return table


def join_split_points(table: List[tuple], total: float, chunk_sec: float) -> List[float]:
    """Chunk boundaries on the joined timeline, in the gap between regions, near ``chunk_sec``."""
    joins = [start - gap_sec() / 2 for start, _, _ in table[1:]]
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

    A time in the gap after a region belongs to the next region for a start and to that
    region's end for an end, so neither lands inside the removed silence.
    """
    index = _end_region(t, table) if is_end else _region_index(t, table)
    compact_start, original_start, length = table[index]
    offset = t - compact_start
    if offset >= length and not is_end and index + 1 < len(table):
        return round(table[index + 1][1], 3)
    return round(original_start + min(max(offset, 0.0), length), 3)


def _end_region(t: float, table: List[tuple]) -> int:
    """The region an end belongs to: one exactly at a region's start closes the region before."""
    index = _region_index(t, table)
    return index - 1 if index and t <= table[index][0] else index


def _region_index(t: float, table: List[tuple]) -> int:
    starts = [start for start, _, _ in table]
    return max(bisect.bisect_right(starts, t) - 1, 0)


def span_start(start: float, end: float, table: List[tuple]) -> tuple[float, int, bool]:
    """``(original start, region index, moved from a tail)`` for a span on the joined timeline.

    A start in a gap opens the next region. So does a start in the last ``TAIL_SEC`` of a
    region when the span runs past that region's end; that is the move the third value
    reports, so the span's end can be kept positive (:func:`_moved_end`).
    """
    index = _region_index(start, table)
    if index + 1 >= len(table):
        return to_original(start, table), index, False
    compact_start, _, length = table[index]
    left = compact_start + length - start
    if left <= 0:
        return round(table[index + 1][1], 3), index + 1, False
    if left < TAIL_SEC and end > compact_start + length:
        return round(table[index + 1][1], 3), index + 1, True
    return to_original(start, table), index, False


def _moved_end(end: float, start: float, compact_length: float, limit: float) -> float:
    """A tail-moved span whose decoded end did not reach its new region keeps its decoded length there."""
    if end > start:
        return end
    return min(start + max(compact_length, 0.0), limit)


def region_end(index: int, table: List[tuple]) -> float:
    """The original end of region ``index``."""
    _, original_start, length = table[index]
    return round(original_start + length, 3)


def map_segment(segment: Any, table: List[tuple]) -> Any:
    """``segment`` and its words on the original timeline.

    A segment spanning a join would otherwise cover the removed gap; with words, its end is
    its last word's end.
    """
    raw_words = getattr(segment, "words", None) or []
    words = [_map_word(word, table) for word in raw_words] or None
    seg_start, seg_end = float(segment.start), float(segment.end)
    start, index, moved = span_start(seg_start, seg_end, table)
    end = to_original(seg_end, table, is_end=True)
    if moved:
        end = _moved_end(end, start, seg_end - seg_start, region_end(index, table))
    start = _start_at_first_word(start, index, raw_words, words, table)
    return intel_timing.replace_fields(segment, start=start, end=round(_segment_end(end, start, words), 3), words=words)


def _start_at_first_word(start: float, index: int, raw_words: list, words: list | None, table: List[tuple]) -> float:
    """The first word's start when it sits in a later region than the segment's start.

    A segment that begins in one region and whose words are all spoken past a join started up
    to minutes early on the file's timeline (10 Cloverfield Lane: "this is the common area"
    13 s before it was said). Its first word knows where the speech is.
    """
    if not words:
        return start
    _, first_index, _ = span_start(float(raw_words[0].start), float(raw_words[0].end), table)
    return float(words[0].start) if first_index > index else start


def _segment_end(end: float, start: float, words: list | None) -> float:
    if words and float(words[-1].end) > start:
        # An end at or before the start (a decoded end short of a word moved past a join) is the last word's.
        end = min(end, float(words[-1].end)) if end > start else float(words[-1].end)
    return max(end, start)


def _map_word(word: Any, table: List[tuple]) -> Any:
    """A word stays in the region it starts in: its end never crosses a gap."""
    word_start, word_end = float(word.start), float(word.end)
    start, index, moved = span_start(word_start, word_end, table)
    end = min(to_original(word_end, table, is_end=True), region_end(index, table))
    if moved:
        end = _moved_end(end, start, word_end - word_start, region_end(index, table))
    return intel_timing.replace_fields(word, start=start, end=round(max(end, start), 3))


def iter_mapped(segments: Iterable[Any], table: List[tuple]) -> Iterator[Any]:
    """Mapped segments, closing the source stream when the consumer stops early."""
    try:
        for segment in segments:
            yield map_segment(segment, table)
    finally:
        close = getattr(segments, "close", None)
        if close:
            close()


def chunk_word_ends(speech_ends, chunk_start: float, chunk_length: float) -> tuple:
    """Where audio ends inside one chunk, on the chunk's timeline: joined region ends, then the chunk's own end.

    A word's DTW correction never moves it past the first of these after its start
    (intel_words.words_from_result).
    """
    inside = [end - chunk_start for end in speech_ends if 0.0 < end - chunk_start < chunk_length]
    return (*inside, chunk_length)


def chunk_words(decode: Plan | None, chunk_start: float, chunk_length: float, timing_corrects: bool) -> intel_words.ChunkWords:
    """What one chunk's words need from the decode plan: where audio ends, file times, whether timing runs."""
    if decode is None:
        return intel_words.ChunkWords(ends=(chunk_length,), timing_corrects=timing_corrects)
    ends = chunk_word_ends(decode.speech_ends(), chunk_start, chunk_length)
    return intel_words.ChunkWords(ends=ends, file_time=decode.file_time, timing_corrects=timing_corrects, masked=decode.masked)
