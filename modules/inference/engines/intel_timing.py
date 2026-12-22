"""Segment timing on INTEL-WHISPER: the speech mask, and the times corrected after decoding.

The engine zeroes the audio outside VAD speech (padded by ``VAD_SPEECH_PAD_MS``) before the
model hears it. Whisper then puts many segment starts inside that digital silence: measured
on a full film against a Parakeet run, 187 of 426 starts after a pause were more than 0.3 s
early, 95 of them in fully zeroed audio, up to 26 s before the words. No speech can start
where the samples are zero, so those starts are wrong by construction.

Changing what the model hears was measured and rejected: fading the mask edges, attenuating
instead of zeroing, and a 200 ms pad each moved the transcript by 17-24% and lost speech or
added hallucinations. So the audio is left exactly as it was and only the times move:

* A start where the detector heard no speech (zeroed silence, or a pad either side of
  speech) moves to the detector's next *unpadded* speech start, less ``START_LEAD_SEC``.
  Silero reports a start about 0.25-0.3 s after speech audibly begins. 300 ms was chosen by
  replaying leads of 0-400 ms offline; live on an Arc A380 it put the median start error
  after a pause at -0.04 s, from -0.26 s. Ends are left alone: they run
  early, not late, so the same move on ends made them worse.
* A segment on a whole-second grid takes its edges from its words when it has them. Whisper
  large-v3 decoding greedily falls into a rhythm of whole-second timestamps (runs of segments
  a whole number of seconds long, see ``is_grid``) that drifts up to 2 s from the speech,
  while the words stay right. Not an OpenVINO GenAI cut: its segment times are the decoder's
  own timestamp tokens. Without words there is nothing inside such a run to correct from.
  IntelWhisperEngine attaches words (``intel_words.on_timeline``) only with
  ``INTEL_WORD_TIMESTAMPS=true`` on a ``word_timestamps=true`` request; on any other request
  its segments carry no words and this rule does not act.

VAD runs once, unpadded, and the pad is applied here with faster-whisper's own rule (a gap
shorter than twice the pad is split at its midpoint). On a full film the result is identical
to asking Silero for padded regions -- the same 743 regions, a bit-identical mask -- so the
detector's real edges come at no cost and the decode does not change.
"""

import bisect
import dataclasses
import math
from argparse import Namespace
from typing import Any, Callable, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from modules.core import config_intel_timing
from modules.inference.engines import extra_speech, first_word

SAMPLE_RATE = 16000

#: How far before the detector's unpadded speech start a corrected segment starts.
START_LEAD_SEC = 0.3

#: A corrected start stays this far inside its first word, so it never passes it. Word times
#: run a little early (DTW), the detector a little late; capping there measured best.
FIRST_WORD_KEEP_SEC = 0.05

#: A correction that would leave a segment shorter than this is not made.
MIN_SEGMENT_SEC = 0.1

#: How close a duration must be to a whole number of seconds to count as grid-placed.
GRID_TOLERANCE_SEC = 0.005

Regions = List[dict]


def speech_regions(
    detect: Callable[..., Regions], audio: np.ndarray, *, threshold: float, min_silence_ms: int, pad_ms: float, extra: Regions = ()
) -> Tuple[Optional[Regions], Regions]:
    """``(unpadded, padded)`` speech regions in seconds; ``unpadded`` is None with the setting off.

    ``detect`` is ``vad.get_speech_timestamps``, passed in so the engine's own reference to it
    is the one called. With the setting off this is the single padded call it always was.
    ``extra`` (extra_speech, unpadded seconds) is joined to the detector's regions and padded
    with them, so the decoder hears it and the start correction treats it as speech.
    """
    total = len(audio) / SAMPLE_RATE
    if not config_intel_timing.INTEL_SEGMENT_TIMING:
        found = detect(audio, threshold=threshold, min_silence_duration_ms=min_silence_ms, speech_pad_ms=pad_ms)
        return None, (extra_speech.joined(found, pad_regions(list(extra), pad_ms, total)) if extra else found)
    unpadded = detect(audio, threshold=threshold, min_silence_duration_ms=min_silence_ms, speech_pad_ms=0)
    if extra:
        unpadded = extra_speech.joined(unpadded, list(extra))
    return unpadded, pad_regions(unpadded, pad_ms, total)


def pad_regions(unpadded: Regions, pad_ms: float, audio_sec: float) -> Regions:
    """faster-whisper's padding loop, applied to unpadded regions (seconds in, seconds out)."""
    pad = SAMPLE_RATE * pad_ms / 1000
    total = int(round(audio_sec * SAMPLE_RATE))
    spans = _to_samples(unpadded)
    for i, span in enumerate(spans):
        if i == 0:
            span["start"] = int(max(0, span["start"] - pad))
        if i == len(spans) - 1:
            span["end"] = int(min(total, span["end"] + pad))
        else:
            _pad_pair(span, spans[i + 1], pad, total)
    return _to_seconds(spans)


def _to_samples(regions: Regions) -> Regions:
    return [{"start": int(round(r["start"] * SAMPLE_RATE)), "end": int(round(r["end"] * SAMPLE_RATE))} for r in regions]


def _to_seconds(spans: Regions) -> Regions:
    """Back to seconds, rounded to the millisecond as vad.get_speech_timestamps reports them."""
    return [{"start": round(s["start"] / SAMPLE_RATE, 3), "end": round(s["end"] / SAMPLE_RATE, 3)} for s in spans]


def _pad_pair(span: dict, following: dict, pad: float, total: int) -> None:
    """Pad the gap between two regions; one shorter than twice the pad is split at its middle."""
    gap = following["start"] - span["end"]
    if gap < 2 * pad:
        span["end"] += int(gap // 2)
        following["start"] = int(max(0, following["start"] - gap // 2))
        return
    span["end"] = int(min(total, span["end"] + pad))
    following["start"] = int(max(0, following["start"] - pad))


def mask_audio(audio: np.ndarray, padded: Regions) -> np.ndarray:
    """A copy of ``audio`` with everything outside the padded speech set to zero."""
    # Work on a copy to avoid mutating the caller's buffer
    masked = np.copy(audio)
    keep = np.zeros_like(audio, dtype=bool)
    for region in padded:
        first, last = int(region["start"] * SAMPLE_RATE), int(region["end"] * SAMPLE_RATE)
        keep[first:last] = True
    masked[~keep] = 0.0
    return masked


def corrected(stream: Iterable[Any], unpadded: Optional[Regions], *, vad_filter: bool, padded: Regions) -> Iterable[Any]:
    """``stream`` with its segment times corrected where there is something to correct from, and its first words shortened.

    Segment times only where the mask applied: ``vad_filter`` on and VAD succeeded (``padded``
    regions), and the setting on (``unpadded`` regions). The regions describe what the model
    heard as silence. First words (first_word) always, and last: here they are on the file's
    timeline with their lead added, and a re-decoded line has only the words it kept.
    """
    if will_correct(unpadded, vad_filter=vad_filter, padded=padded):
        stream = correct_segments(stream, unpadded)
    return first_word.in_stream(stream)


def will_correct(unpadded: Optional[Regions], *, vad_filter: bool, padded: Regions) -> bool:
    """Whether :func:`corrected` will correct the stream: vad_filter on, VAD found speech, the setting on."""
    return bool(vad_filter and padded and unpadded)


def correct_segments(segments: Iterable[Any], unpadded: Regions) -> Iterator[Any]:
    """The segments with corrected times, in order; text is never touched.

    A grid segment with words is held back until the next segment arrives, because its end
    may extend up to that segment's corrected start and no further. Every other segment is
    yielded as soon as it is decoded. Closing this stream closes the decoder's, which is
    what releases the worker when a task is paused (resumable_decode).
    """
    corrector = _Corrector(unpadded)
    try:
        for segment in segments:
            yield from corrector.feed(segment)
        yield from corrector.finish()
    finally:
        _close(segments)


class _Corrector:
    """The state one corrected stream carries from segment to segment."""

    def __init__(self, unpadded: Regions):
        self.unpadded = unpadded
        self.starts = [region["start"] for region in unpadded]
        self.previous_end: Optional[float] = None
        self.held: Optional[Any] = None
        self.held_original: Optional[Any] = None

    def feed(self, segment: Any) -> List[Any]:
        """What can be yielded once ``segment`` has arrived."""
        fixed = _corrected_start(segment, self.unpadded, self.starts, self.previous_end)
        self.previous_end = float(fixed.end)
        out = [] if self.held is None else [self._release(float(fixed.start))]
        self.held = _held_for_next_start(segment, fixed)
        self.held_original = segment if self.held is not None else None
        return out if self.held is not None else [*out, fixed]

    def finish(self) -> List[Any]:
        """The held segment, if any, with nothing after it to cap its end."""
        return [] if self.held is None else [self._release(math.inf)]

    def _release(self, next_start: float) -> Any:
        """The held segment, ending by ``next_start``; left unmoved if moving it would leave it too short.

        A grid segment moved onto words past its old end can find the next segment starting
        before those words end; capped there, it could shrink to nothing.
        """
        out = _extended_end(self.held, next_start)
        if self.held is self.held_original or float(out.end) - float(out.start) >= MIN_SEGMENT_SEC:
            return out
        return _extended_end(self.held_original, next_start)


def _held_for_next_start(original: Any, fixed: Any) -> Optional[Any]:
    """``fixed`` when its end depends on the next segment (a grid segment with words), else None."""
    return fixed if is_grid(original) and getattr(original, "words", None) else None


def _close(segments: Iterable[Any]) -> None:
    close = getattr(segments, "close", None)
    if close is not None:
        close()


def is_grid(segment: Any) -> bool:
    """Whether the decoder placed ``segment`` on its whole-second grid (1.00 s, 2.00 s, ...)."""
    duration = float(segment.end) - float(segment.start)
    return duration >= 1 - GRID_TOLERANCE_SEC and abs(duration - round(duration)) < GRID_TOLERANCE_SEC


def _corrected_start(segment: Any, unpadded: Regions, starts: List[float], previous_end: Optional[float]) -> Any:
    words = getattr(segment, "words", None)
    start = _new_start(segment, words, unpadded, starts, previous_end)
    if start == segment.start or _end_with_words(segment, words) - start < MIN_SEGMENT_SEC:
        return segment
    return _replace(segment, start=round(start, 3), words=_first_word_from(words, start))


def _new_start(segment: Any, words: Optional[List[Any]], unpadded: Regions, starts: List[float], previous_end: Optional[float]) -> float:
    """Where ``segment`` should start: from its words on the grid, else out of any silence."""
    if words and is_grid(segment):
        return _start_from_words(words, previous_end)
    start = _start_after_silence(float(segment.start), unpadded, starts)
    if words:
        start = min(start, max(float(segment.start), words[0].end - FIRST_WORD_KEEP_SEC))
    return start


def _end_with_words(segment: Any, words: Optional[List[Any]]) -> float:
    """The end ``segment`` will have: a grid segment with words is extended to its last word.

    A grid run that drifted early can end before its first word starts; judged by its own
    end, moving it onto its words would look like leaving nothing of it.
    """
    if words and is_grid(segment):
        return max(float(segment.end), float(words[-1].end))
    return float(segment.end)


def _start_from_words(words: List[Any], previous_end: Optional[float]) -> float:
    """A grid segment starts at its first word, but never before the segment ahead of it ends."""
    start = float(words[0].start)
    return start if previous_end is None else max(start, float(previous_end))


def _start_after_silence(start: float, unpadded: Regions, starts: List[float]) -> float:
    """``start`` moved to the next speech start less the lead, if the detector heard no speech there."""
    index = bisect.bisect_right(starts, start)
    if index and start < unpadded[index - 1]["end"]:
        return start
    if index == len(unpadded):
        return start
    return max(start, unpadded[index]["start"] - START_LEAD_SEC)


def _extended_end(segment: Any, next_start: float) -> Any:
    """A held grid segment ends at its last word, never before it did nor past the next start."""
    words = segment.words
    # A segment moved onto words past its old end starts after that end; it may not end before it starts.
    own_end = max(float(segment.end), float(segment.start))
    end = min(max(own_end, float(words[-1].end)), max(next_start, own_end))
    clipped = _last_word_to(words, end)
    if end == segment.end and clipped is words:
        return segment
    # Clip even when the end itself did not move: a last word running past an end held at
    # the next segment's start would otherwise overlap that segment.
    return _replace(segment, end=round(end, 3), words=clipped)


def _first_word_from(words: Optional[List[Any]], start: float) -> Optional[List[Any]]:
    """The words with the first one starting no earlier than ``start`` (never past its own end)."""
    if not words or words[0].start >= start:
        return words
    return [_replace(words[0], start=round(min(start, words[0].end), 3)), *words[1:]]


def _last_word_to(words: List[Any], end: float) -> List[Any]:
    """The words with the last one, if it crosses ``end``, ending there.

    A last word that starts at or after ``end`` lies wholly outside the segment, which is a
    word-attachment fault, not a timing one: clipping it would only squash it to nothing at
    its own start, still outside. It is left as it is.
    """
    last = words[-1]
    if last.end <= end or last.start >= end:
        return words
    return [*words[:-1], _replace(last, end=round(end, 3))]


def replace_fields(obj: Any, **changes: Any) -> Any:
    """Public name for :func:`_replace`, used by ``intel_compact`` to map segments and words."""
    return _replace(obj, **changes)


def _replace(obj: Any, **changes: Any) -> Any:
    """A copy of a dataclass or Namespace segment/word with ``changes`` applied."""
    if dataclasses.is_dataclass(obj):
        return _replace_dataclass(obj, changes)
    return _replace_namespace(obj, changes)


def _replace_dataclass(obj: Any, changes: dict) -> Any:
    names = {field.name for field in dataclasses.fields(obj)}
    return dataclasses.replace(obj, **{key: value for key, value in changes.items() if key in names})


def _replace_namespace(obj: Any, changes: dict) -> Any:
    """``words`` is only set on an object that has it: the engine's plain segments must not grow one."""
    fields = vars(obj)
    if "words" not in fields:
        changes = {key: value for key, value in changes.items() if key != "words"}
    return Namespace(**{**fields, **changes})
