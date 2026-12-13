"""Drifted grid runs: whole-second grid segments the decoder slid off their speech, words intact.

Whisper large-v3 decoding greedily can fall into a rhythm of whole-second timestamps that
drifts away from the speech while the words stay on it (intel_timing.is_grid). Past
intel_words.FAR_OUTSIDE_SEC such a run looks like a hallucination and would lose its words;
this module finds the runs, logs each one, and says which keep their words
(INTEL_KEEP_DRIFTED_GRID_WORDS, see intel_words.drop_far_segments).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterator

from modules.core import config_intel
from modules.inference.engines import intel_timing

logger = logging.getLogger(__name__)

#: How closely the segments of a drifted grid run must agree on how far their words are
#: from them. A run the decoder slid off its speech moves as one: on Squid Game (2021) S01E02
#: (Korean, Arc A380) fourteen 1-2 s grid segments sat about 6 s before the same lines,
#: decoded on time elsewhere. Unrelated hallucinations do not agree: the only two adjacent
#: far-off grid segments on Cars (2006) had words 17.3 s and 13.1 s away.
DRIFT_AGREEMENT_SEC = 1.0


def kept_runs(
    segments: list[Any], buckets: list[list[Any]], far: list[int], where: tuple[float, Callable[[float], float]], *, timing_corrects: bool
) -> set[int]:
    """Log every drifted run among the ``far`` segments; return their segments when they keep their words.

    They do when INTEL_KEEP_DRIFTED_GRID_WORDS is on and segment timing will run
    (``timing_corrects``), the only thing that can use the words. ``where`` is the chunk's
    offset and the decoded-to-file time mapping, for the log line.
    """
    keep = _keeps(timing_corrects)
    runs = _drifted_grid_runs(segments, buckets, far)
    for run in runs:
        _log_drifted_run(segments, buckets, run, where, timing_corrects)
    return {index for run in runs for index in run} if keep else set()


def _log_drifted_run(
    segments: list[Any], buckets: list[list[Any]], run: list[int], where: tuple[float, Callable[[float], float]], timing_corrects: bool
) -> None:
    """One INFO line per drifted run: segment and first-word starts on the file's timeline, and why words stay or go."""
    offset, file_time = where
    pairs = ", ".join(f"{file_time(segments[i].start + offset):.2f}->{file_time(buckets[i][0].start + offset):.2f}" for i in run)
    distances = [buckets[i][0].start - segments[i].start for i in run]
    logger.info(
        "[Intel] Drifted grid run: %d segments, words %.2f-%.2f s from them (segment->first word: %s); "
        "words %s (INTEL_KEEP_DRIFTED_GRID_WORDS=%s, segment timing %s).",
        len(run),
        min(distances),
        max(distances),
        pairs,
        *_why(timing_corrects),
    )


def _keeps(timing_corrects: bool) -> bool:
    """INTEL_KEEP_DRIFTED_GRID_WORDS is on, and segment timing will run to use the words."""
    return config_intel.INTEL_KEEP_DRIFTED_GRID_WORDS and timing_corrects


def _why(timing_corrects: bool) -> tuple[str, str, str]:
    """``(kept|dropped, the setting, segment timing on|off)`` for the log line."""
    setting = "true" if config_intel.INTEL_KEEP_DRIFTED_GRID_WORDS else "false"
    return ("kept" if _keeps(timing_corrects) else "dropped", setting, "on" if timing_corrects else "off")


def _drifted_grid_runs(segments: list[Any], buckets: list[list[Any]], far: list[int]) -> list[list[int]]:
    """The far-off segments that are a whole-second grid run slid off its speech, words intact, run by run.

    Whisper large-v3 decoding greedily can fall into a rhythm of whole-second timestamps that
    drifts away from the speech while the words stay on it (intel_timing.is_grid). Past
    FAR_OUTSIDE_SEC that looks like a hallucination, a lone "you" whose word DTW laid
    somewhere else, and those must still lose their words. A run is told apart by three
    things a hallucination does not have together: two or more adjacent far-off grid
    segments, words lying over no other segment's words, and the same distance to their
    words, within DRIFT_AGREEMENT_SEC, for every segment of the run.
    """
    return [run for run in _adjacent_runs(_grid_candidates(segments, buckets, far)) if _moves_as_one(segments, buckets, run)]


def _grid_candidates(segments: list[Any], buckets: list[list[Any]], far: list[int]) -> list[int]:
    """The far-off grid segments whose words lie over no other segment's words, far-off ones included."""
    return [i for i in far if intel_timing.is_grid(segments[i]) and not _lies_over(buckets[i], _words_outside(buckets, {i}))]


def _words_outside(buckets: list[list[Any]], excluded: set[int]) -> list[Any]:
    """Every word of the segments not in ``excluded``."""
    return [w for index, words in enumerate(buckets) if index not in excluded for w in words]


def _moves_as_one(segments: list[Any], buckets: list[list[Any]], run: list[int]) -> bool:
    """Whether ``run`` has two or more segments, each one line moved whole, all as far from their words.

    Agreeing on the first word's distance is not enough alone: a segment's later words could
    be scattered elsewhere. Each segment's words must also span no more than the segment
    does, give or take DRIFT_AGREEMENT_SEC, so every word moved with the first.
    """
    offsets = [buckets[i][0].start - segments[i].start for i in run]
    agree = len(run) >= 2 and max(offsets) - min(offsets) <= DRIFT_AGREEMENT_SEC
    return agree and all(_words_fit(segments[i], buckets[i]) for i in run)


def _words_fit(segment: Any, words: list[Any]) -> bool:
    """Whether ``words`` span no more than ``segment`` does, give or take DRIFT_AGREEMENT_SEC."""
    return words[-1].end - words[0].start <= segment.end - segment.start + DRIFT_AGREEMENT_SEC


def _lies_over(words: list[Any], others: list[Any]) -> bool:
    """Whether any of ``words`` overlaps one of ``others`` by more than a 20 ms frame."""
    return any(min(w.end, o.end) - max(w.start, o.start) > 0.02 for w in words for o in others)


def _adjacent_runs(indices: list[int]) -> Iterator[list[int]]:
    """``indices`` (ascending) split into runs of consecutive numbers."""
    run: list[int] = []
    for index in indices:
        if run and index != run[-1] + 1:
            yield run
            run = []
        run.append(index)
    if run:
        yield run
