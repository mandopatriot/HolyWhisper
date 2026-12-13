"""How an answer's word times were made: the top-level ``word_timing`` field.

Clients that correct word times themselves need to know which method produced them, since
each leans differently:

- ``"dtw"``: Whisper's cross-attention alignment (the openai-whisper DTW method), used by
  INTEL-WHISPER, FASTER-WHISPER and OPENAI-WHISPER. Its words run early by a steady amount
  (about 0.17 s against Parakeet on a full film); INTEL-WHISPER already adds back
  INTEL_WORD_LEAD_SEC and says so in ``word_lead_corrected_sec``.
- ``"asr"``: the model's own token timestamps (PARAKEET and CANARY, NeMo).
- ``"align"``: WhisperX's wav2vec2 forced alignment, which replaces the engine's words when
  diarization aligned the transcript.

Only answers that carry words get the field. A client that sees no field is talking to a
server that predates it, or to a stock server; those are all DTW.
"""

from __future__ import annotations

from typing import Any

from modules.core import engine_registry
from modules.inference.engines import intel_words

WORD_TIMING = "word_timing"

_BY_ENGINE = {
    engine_registry.ENGINE_INTEL_WHISPER: "dtw",
    engine_registry.ENGINE_FASTER_WHISPER: "dtw",
    engine_registry.ENGINE_OPENAI_WHISPER: "dtw",
    engine_registry.ENGINE_PARAKEET: "asr",
    engine_registry.ENGINE_CANARY: "asr",
}


def markers(engine: str, segments: list[Any]) -> dict[str, Any]:
    """The top-level word-timing fields for an answer from ``engine`` with these ``segments``.

    ``word_timing`` names the method; ``word_lead_corrected_sec`` (intel_words.lead_marker)
    is added only when the INTEL engine's own DTW words reach the answer. Words that
    diarization re-aligned were never corrected, so they don't get it.
    """
    if not _has_words(segments):
        return {}
    if _aligned(segments):
        return {WORD_TIMING: "align"}
    kind = _BY_ENGINE.get(engine)
    return {**({WORD_TIMING: kind} if kind else {}), **intel_words.lead_marker(engine, segments)}


def _has_words(segments: list[Any]) -> bool:
    return any(isinstance(seg, dict) and seg.get("words") for seg in segments)


def _aligned(segments: list[Any]) -> bool:
    """Whether diarization aligned these segments with WhisperX.

    diarization._format_diarized_segments, which formats an aligned and diarized result, is
    the only producer of a ``speaker`` key (``None`` where no speaker was assigned); every
    fallback returns the engine's own segments without one.
    """
    return any(isinstance(seg, dict) and "speaker" in seg for seg in segments)
