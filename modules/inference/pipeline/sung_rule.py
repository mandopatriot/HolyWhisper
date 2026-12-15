"""Which segments are sung, and which sung runs are background songs: the rule, on numbers alone.

A character singing in the scene belongs in the subtitle; a song on the soundtrack does not.
Two measurements per segment decide it, both made elsewhere:

- ``tags``: the sound tagger's Speech and Singing probabilities, averaged over the segment
  (AudioSet classes, from the original mix). A segment is *sung* when Singing stands at or
  above ``ratio`` against Speech: ``log10((singing + 0.001) / (speech + 0.001))``.
- ``voices``: a speaker embedding of the segment's voice, taken from the vocal stem.

Scene singers also speak; soundtrack singers never do. So the *dialogue speakers* are
clustered from the segments that are confidently speech, sung segments less than
``run_gap_sec`` apart form a run, and the run's mean voice is compared with every speaker.
A run that matches none (best cosine below ``match``) is a background song. Inside such a
run, a segment with clear speech (``keep_speech``) is somebody talking over the song, and
is kept as an ordinary line. A run that matches none but holds less than ``min_run_sec`` of
sung segments is too little to judge: a spoken "Aww." over music reads as sung and its
voice matches nobody, so the run is kept as ordinary lines.

Measured on eight titles with human subtitles (docs/TUNING.md): 88% of sung lines found, 99%
of scene singing kept, 62% of background-song lines dropped, 0.2% of spoken lines lost. Its
known miss is a soundtrack song with characters talking over it: their voices are in the
run, so it reads as scene singing and is kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

#: A sung segment's verdict. ``SCENE`` is kept and marked; ``BACKGROUND`` is dropped;
#: ``SUNG`` is sung with no verdict (no voice, or no dialogue speakers to compare with).
SCENE, BACKGROUND, SUNG = "scene", "background", "sung"

_EPS = 1e-3


@dataclass(frozen=True)
class Thresholds:
    """The rule's numbers. The first three, ``min_run_sec`` and the two ``mark_short_*`` are settings (config_sung); the rest are fixed."""

    ratio: float = -0.75  # sung at or above this log10 Singing/Speech ratio
    match: float = 0.35  # a run is scene singing at or above this cosine to a dialogue speaker
    keep_speech: float = 0.15  # never drop a segment with at least this Speech probability
    clean_ratio: float = -1.5  # dialogue speakers come from segments below this ratio ...
    clean_speech: float = 0.2  # ... and with at least this Speech probability
    speaker_sec: float = 30.0  # a voice is a dialogue speaker with at least this much clean speech
    run_gap_sec: float = 5.0  # sung segments closer than this are one run
    link: float = 0.7  # cosine distance at which voices stop being the same speaker
    min_run_sec: float = 6.0  # a run with less sung time than this is never called a background song
    mark_short_run_sec: float = 10.0  # in a marked run with less sung time than this ...
    mark_short_ratio: float = 0.0  # ... a line keeps its note only at or above this ratio (a shout is not a song)


def sung_ratio(tags: np.ndarray) -> np.ndarray:
    """Per segment, Singing against Speech (log10); ``tags`` is ``(n, 2)``: Speech, Singing."""
    tags = np.asarray(tags, dtype=np.float64).reshape(-1, 2)
    return np.log10((tags[:, 1] + _EPS) / (tags[:, 0] + _EPS))


def verdicts(segments: Sequence[Any], tags: np.ndarray, voices: Optional[np.ndarray], limits: Thresholds = Thresholds()) -> list:
    """One verdict per segment: None for speech, else ``SCENE``, ``BACKGROUND`` or ``SUNG``.

    ``voices`` is ``(n, d)`` with a row of NaN where a segment has no usable voice, or None
    when no vocal stem exists; without voices, every sung segment is ``SUNG``.
    """
    tags = np.asarray(tags, dtype=np.float64).reshape(-1, 2)
    ratio = sung_ratio(tags)
    out: list = [SUNG if value >= limits.ratio else None for value in ratio]
    if voices is not None and any(out):
        _judge_runs(out, segments, (tags, ratio), np.asarray(voices, dtype=np.float64), limits)
    _unmark_short_runs(out, segments, ratio, limits)
    return out


def _unmark_short_runs(out: list, segments: Sequence[Any], ratio: np.ndarray, limits: Thresholds) -> None:
    """In a short run of marked lines, keep as ordinary the lines that hear more Speech than Singing.

    Shouted dialogue over music comes alone or in short bursts; scene songs come in long runs.
    """
    if limits.mark_short_run_sec <= 0:
        return
    marked = _marked(out, segments)
    for run in _runs(segments, marked, limits.run_gap_sec):
        if _sung_seconds(segments, run) < limits.mark_short_run_sec:
            _unmark_speech(out, run, ratio, limits.mark_short_ratio)


def _marked(out: list, segments: Sequence[Any]) -> list:
    """Indexes of the lines that would carry music notes, in time order."""
    return _in_time_order(segments, [k for k, verdict in enumerate(out) if verdict in (SCENE, SUNG)])


def _unmark_speech(out: list, run: list, ratio: np.ndarray, minimum: float) -> None:
    for k in run:
        if ratio[k] < minimum:
            out[k] = None


def _judge_runs(out: list, segments: Sequence[Any], measured: tuple, voices: np.ndarray, limits: Thresholds) -> None:
    """Replace ``SUNG`` in ``out`` with each run's verdict, where there are speakers to compare with."""
    tags, ratio = measured
    voiced = ~np.isnan(voices).any(axis=1)
    clean = voiced & (ratio < limits.clean_ratio) & (tags[:, 0] >= limits.clean_speech)
    speakers = _speakers(segments, voices, np.flatnonzero(clean), limits)
    if speakers is None:
        return
    for run in _runs(segments, _in_time_order(segments, _sung_with_a_voice(out, voiced)), limits.run_gap_sec):
        scene = _best_match(voices[run].mean(axis=0), speakers) >= limits.match
        if scene or _sung_seconds(segments, run) >= limits.min_run_sec:
            _set_run(out, run, scene, (tags, limits))
        else:
            _keep_as_ordinary(out, run)


def _sung_seconds(segments: Sequence[Any], run: list) -> float:
    return float(sum(_duration(segments[k]) for k in run))


def _keep_as_ordinary(out: list, run: list) -> None:
    """A run too short to judge, in a voice that matched nobody: ordinary lines, not sung ones.

    Unmarked on purpose. What this saves is mostly speech the tagger heard as singing; a
    music note on it would be wrong more often than right.
    """
    for k in run:
        out[k] = None


def _sung_with_a_voice(out: list, voiced: np.ndarray) -> list:
    return [k for k, verdict in enumerate(out) if verdict and voiced[k]]


def _in_time_order(segments: Sequence[Any], indexes: list) -> list:
    return sorted(indexes, key=lambda k: _start(segments[k]))


def _set_run(out: list, run: list, scene: bool, context: tuple) -> None:
    tags, limits = context
    for k in run:
        out[k] = SCENE if scene else _in_background_run(tags[k, 0], limits)


def _in_background_run(speech: float, limits: Thresholds) -> Optional[str]:
    """Clear speech inside a background run is somebody talking over the song: an ordinary line."""
    return None if speech >= limits.keep_speech else BACKGROUND


def _speakers(segments: Sequence[Any], voices: np.ndarray, clean: np.ndarray, limits: Thresholds) -> Optional[np.ndarray]:
    """Unit centroids of the dialogue speakers, ``(k, d)``, or None when there are none.

    ``clean`` indexes the segments that are confidently speech; a cluster of their voices is
    a speaker once its segments add up to ``speaker_sec``.
    """
    if clean.size == 0:
        return None
    labels = _clusters(voices[clean], limits.link)
    lengths = np.array([_duration(segments[k]) for k in clean])
    spoken_enough = _labels_with(labels, lengths, limits.speaker_sec)
    if not spoken_enough:
        return None
    return np.stack([_unit(voices[clean[labels == label]].mean(axis=0)) for label in spoken_enough])


def _labels_with(labels: np.ndarray, lengths: np.ndarray, seconds: float) -> list:
    """The cluster labels whose segments last at least ``seconds`` in total."""
    return [label for label in np.unique(labels) if lengths[labels == label].sum() >= seconds]


def _clusters(vectors: np.ndarray, link: float) -> np.ndarray:
    """Average-link clusters by cosine distance: one label per vector, merged while within ``link``.

    The nearest-neighbour chain: follow each cluster to its nearest neighbour until two name
    each other, and merge those. Average linkage never brings a merged cluster closer to a
    third than its parts were, so a pair that names each other at more than ``link`` is
    finished, and the labels equal a full hierarchy cut at ``link``. O(n^2) for n segments.
    """
    unit = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
    dist = 1.0 - unit @ unit.T
    np.fill_diagonal(dist, np.inf)
    state = _Linkage(dist, link)
    chain: list = []
    while state.open.any():
        if not chain:
            chain.append(int(np.flatnonzero(state.open)[0]))
        state.step(chain)
    return state.labels


class _Linkage:
    """The working state of :func:`_clusters`: distances between open clusters, sizes, labels."""

    def __init__(self, dist: np.ndarray, link: float) -> None:
        self.dist, self.link = dist, link
        self.size = np.ones(len(dist))
        self.open = np.ones(len(dist), dtype=bool)
        self.labels = np.arange(len(dist))

    def step(self, chain: list) -> None:
        """Extend ``chain`` by its last cluster's nearest neighbour, or close the pair that name each other."""
        previous = chain[-2] if len(chain) > 1 else None
        nearest = self.nearest(chain[-1], previous)
        if nearest is None or nearest == previous:
            self.close(chain[-1], nearest)
            del chain[-2:]
        else:
            chain.append(nearest)

    def nearest(self, cluster: int, previous: Optional[int]) -> Optional[int]:
        """The open cluster nearest ``cluster`` (``previous`` on a tie), or None when it is the last one."""
        row = self.dist[cluster]
        best = int(row.argmin())
        if not np.isfinite(row[best]):
            return None
        return previous if previous is not None and row[previous] <= row[best] else best

    def close(self, first: int, second: Optional[int]) -> None:
        """Merge two clusters that name each other within ``link``; otherwise both are finished."""
        if second is None or self.dist[first, second] > self.link:
            self._retire(first)
            if second is not None:
                self._retire(second)
            return
        merged = (self.size[first] * self.dist[first] + self.size[second] * self.dist[second]) / (self.size[first] + self.size[second])
        self.labels[self.labels == self.labels[second]] = self.labels[first]
        self.size[first] += self.size[second]
        self._retire(second)
        self.dist[first], self.dist[:, first] = merged, merged
        self.dist[first, first] = np.inf
        self.dist[first, ~self.open] = self.dist[~self.open, first] = np.inf

    def _retire(self, cluster: int) -> None:
        self.open[cluster] = False
        self.dist[cluster], self.dist[:, cluster] = np.inf, np.inf


def _runs(segments: Sequence[Any], sung: list, gap_sec: float) -> list:
    """``sung`` (segment indexes, in time order) grouped where no more than ``gap_sec`` apart.

    The gap is measured from the furthest end the run has reached, not from its last
    segment's: a short segment inside a longer one must not cut the run short.
    """
    runs: list = []
    reached = 0.0
    for k in sung:
        if runs and _start(segments[k]) - reached <= gap_sec:
            runs[-1].append(k)
            reached = max(reached, _end(segments[k]))
        else:
            runs.append([k])
            reached = _end(segments[k])
    return runs


def _best_match(voice: np.ndarray, speakers: np.ndarray) -> float:
    return float((speakers @ _unit(voice)).max())


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / (np.linalg.norm(vector) + 1e-9)


def _start(segment: Any) -> float:
    return float(segment.get("start") or 0.0)


def _end(segment: Any) -> float:
    return float(segment.get("end") or _start(segment))


def _duration(segment: Any) -> float:
    return max(0.0, _end(segment) - _start(segment))
