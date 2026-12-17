"""How an answer's word times were made: the top-level ``word_timing`` field.

Clients that correct word times themselves need to know which method produced them, since
each leans differently:

- ``"dtw"``: Whisper's cross-attention alignment (the openai-whisper DTW method), used by
  INTEL-WHISPER, FASTER-WHISPER and OPENAI-WHISPER, and by the Whisper companion that serves
  PARAKEET and CANARY requests their own model can't take (nemo_routing). Its words run early
  by a steady amount that depends on the model (about 0.17 s for large-v3 and 0.08 s for
  large-v3-turbo against Parakeet). INTEL-WHISPER already moves its words later by its model's
  lead (intel_words.lead_for: INTEL_WORD_LEAD_SEC when that is set, else the model's own) and
  says so in ``word_lead_corrected_sec``: that lead is the most any word moved, since a word
  near the end of its audio moves only as far as that end.
- ``"asr"``: the model's own token timestamps (PARAKEET on its own model, which tags those
  segments; base.SegmentWrapper.word_timing). CANARY's export has no token timestamps, so its
  own segments carry no words, and only its companion's words are ever timed.
- ``"align"``: WhisperX's wav2vec2 forced alignment, which replaces the engine's words when
  diarization aligned the transcript.
- ``"mixed"``: a PARAKEET answer whose language runs went to both its own model and its
  companion (multilingual segmentation, gap filling). Each segment with words then
  carries its own ``word_timing``.

Only answers that carry words get the field. A client that sees no field is talking to a
server that predates it, or to a stock server; those are all DTW.
"""

from __future__ import annotations

from typing import Any, Optional

from modules.core import config, engine_registry
from modules.inference.engines import intel_words

WORD_TIMING = "word_timing"
MIXED = "mixed"

#: Each engine's method for words that carry no tag of their own. PARAKEET tags the words its
#: own model times ("asr"), so its untagged words, like all of CANARY's, are the companion's.
_BY_ENGINE = {
    engine_registry.ENGINE_INTEL_WHISPER: "dtw",
    engine_registry.ENGINE_FASTER_WHISPER: "dtw",
    engine_registry.ENGINE_OPENAI_WHISPER: "dtw",
    engine_registry.ENGINE_PARAKEET: "dtw",
    engine_registry.ENGINE_CANARY: "dtw",
}


def markers(engine: str, segments: list[Any]) -> dict[str, Any]:
    """The top-level word-timing fields for an answer from ``engine`` with these ``segments``.

    Reads each segment's own tag and removes it, except in a mixed answer, where every segment
    with words keeps (or gets) its method. ``word_lead_corrected_sec`` (intel_words.lead_marker)
    is added only when the INTEL engine's own DTW words reach the answer; words that
    diarization re-aligned were never corrected, so they don't get it.
    """
    worded = _worded(segments)
    kind = _answer_kind(engine, segments, worded)
    if kind == MIXED:
        _tag_each(worded, engine)
    else:
        _untag(segments)
    if kind in ("dtw", "asr"):
        return {WORD_TIMING: kind, **intel_words.lead_marker(engine, segments, intel_words.lead_for(config.model_id_for_engine(engine)))}
    return {WORD_TIMING: kind} if kind else {}


def _answer_kind(engine: str, segments: list[Any], worded: list[dict]) -> Optional[str]:
    """The answer's method; None when it has no words or its engine's method is unknown."""
    if not worded:
        return None
    if _aligned(segments):
        return "align"
    return _one_kind({_kind(seg, engine) for seg in worded})


def _one_kind(kinds: set) -> Optional[str]:
    if None in kinds:
        return None
    return kinds.pop() if len(kinds) == 1 else MIXED


def _worded(segments: list[Any]) -> list[dict]:
    return [seg for seg in segments if isinstance(seg, dict) and seg.get("words")]


def _tag_each(worded: list[dict], engine: str) -> None:
    """In a mixed answer, every segment with words names its own method."""
    for seg in worded:
        seg[WORD_TIMING] = _kind(seg, engine)


def _kind(seg: dict, engine: str) -> Optional[str]:
    return seg.get(WORD_TIMING) or _BY_ENGINE.get(engine)


def _untag(segments: list[Any]) -> None:
    for seg in segments:
        if isinstance(seg, dict):
            seg.pop(WORD_TIMING, None)


def _aligned(segments: list[Any]) -> bool:
    """Whether diarization aligned these segments with WhisperX.

    diarization._format_diarized_segments, which formats an aligned and diarized result, is
    the only producer of a ``speaker`` key (``None`` where no speaker was assigned); every
    fallback returns the engine's own segments without one.
    """
    return any(isinstance(seg, dict) and "speaker" in seg for seg in segments)
