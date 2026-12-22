"""How an answer's word times were made: the top-level ``word_timing`` field.

Clients that correct word times themselves need to know which method produced them, since
each leans differently:

- ``"dtw"``: Whisper's cross-attention alignment (the DTW method of OpenAI's reference
  Whisper), used by INTEL-WHISPER and FASTER-WHISPER, and by the Whisper companion that serves
  the PARAKEET requests its own model can't take (nemo_routing). Its words run early
  by a steady amount that depends on the model (about 0.17 s for large-v3 and 0.08 s for
  large-v3-turbo against Parakeet). INTEL-WHISPER and FASTER-WHISPER (the companion included)
  already move their words later by their model's lead (intel_words.lead_for and
  fw_word_lead.lead_for: the engine's setting when it is set, else the model's own) and say so
  in ``word_lead_corrected_sec``: that lead is the most it moves a word, since a word near the
  end of its audio moves only as far as that end. FASTER-WHISPER's first words can start later
  still (fw_first_word), which isn't part of the lead.
- ``"asr"``: the model's own token timestamps (PARAKEET on its own model, which tags those
  segments; base.SegmentWrapper.word_timing).
- ``"mixed"``: a PARAKEET answer whose language runs went to both its own model and its
  companion (multilingual segmentation, gap filling). Each segment with words then
  carries its own ``word_timing``.

Only answers that carry words get the field. A client that sees no field is talking to a
server that predates it, or to a stock server; those are all DTW.
"""

from __future__ import annotations

from typing import Any, Optional

from modules.core import config, engine_registry
from modules.inference.engines import fw_word_lead, intel_words

WORD_TIMING = "word_timing"
MIXED = "mixed"

#: Each engine's method for words that carry no tag of their own. PARAKEET tags the words its
#: own model times ("asr"), so its untagged words are the companion's.
_BY_ENGINE = {
    engine_registry.ENGINE_INTEL_WHISPER: "dtw",
    engine_registry.ENGINE_FASTER_WHISPER: "dtw",
    engine_registry.ENGINE_PARAKEET: "dtw",
}

#: The engines whose DTW words FASTER-WHISPER makes, and corrects: its own, and the companion's.
_FASTER_WHISPER_WORDS = (engine_registry.ENGINE_FASTER_WHISPER, engine_registry.ENGINE_PARAKEET)


def markers(engine: str, segments: list[Any], model_id: Optional[str] = None) -> dict[str, Any]:
    """The top-level word-timing fields for an answer from ``engine`` with these ``segments``.

    ``model_id`` is the model that answered, whose lead is reported: a translation on a turbo unit
    runs on large-v3 (translation_swap). Not given, it's the engine's configured model.

    Reads each segment's own tag and removes it, except in a mixed answer, where every segment
    with words keeps (or gets) its method. ``word_lead_corrected_sec`` is added only when DTW
    words that INTEL-WHISPER or FASTER-WHISPER corrected reach the answer.
    """
    worded = _worded(segments)
    kind = _answer_kind(engine, worded)
    if kind == MIXED:
        _tag_each(worded, engine)
    else:
        _untag(segments)
    return {WORD_TIMING: kind, **_lead_marker(engine, segments, kind, model_id)} if kind else {}


def _lead_marker(engine: str, segments: list[Any], kind: str, model_id: Optional[str]) -> dict[str, float]:
    """``word_lead_corrected_sec`` for an answer whose DTW words the engine moved later, else empty."""
    if kind not in ("dtw", MIXED):
        return {}
    model = model_id or config.model_id_for_engine(engine)
    if engine in _FASTER_WHISPER_WORDS:
        return {intel_words.LEAD_MARKER: fw_word_lead.lead_for(model)}
    return intel_words.lead_marker(engine, segments, intel_words.lead_for(model))


def _answer_kind(engine: str, worded: list[dict]) -> Optional[str]:
    """The answer's method; None when it has no words or its engine's method is unknown."""
    if not worded:
        return None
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
