"""Decode a lowercase stream again on FASTER-WHISPER: three or more segments with no capitals or punctuation.

faster-whisper on the CPU writes the same failure INTEL-WHISPER does (intel_flat_redecode): a run of
segments in one lowercase stream, several speakers' lines run together. With
``FW_FLAT_REDECODE`` on, such a run is decoded again as its own clip, starting one segment
earlier, with a short punctuated style text as ``initial_prompt``, and replaces the run only
when the re-decode passes the same tests as INTEL-WHISPER's (capitals and punctuation back, at
least 80% of the words kept, no line three times, no echo of the style text) and adds no more
than 20% words. Otherwise the original stays.

Segments stream through one at a time: one segment is held back while it could start a stream,
so a caller that stops reading early still gets every segment it was handed. An auto-language
request uses the language faster-whisper detected (known before the segments are read) when its
probability is at least 0.5; below that the streams are left alone.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import re
from typing import Any, Callable, Iterable, Iterator, List, Optional

from modules.core import config_intel
from modules.inference.engines import intel_flat_redecode as flat

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MAX_ADDED = 0.20
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def _word_count(items: List[Any]) -> int:
    return sum(len(_WORD.findall(str(item.text or "").lower())) for item in items)


def _added_share(new: List[Any], old: List[Any]) -> float:
    """How many more words the re-decode has than the original, as a share of the original's."""
    before, after = _word_count(old), _word_count(new)
    return (after - before) / before if before else 0.0


def accepted(new: List[Any], old: List[Any]) -> bool:
    """INTEL-WHISPER's tests, plus at most 20% more words than the stream had."""
    return bool(new) and flat.accepted(new, old) and _added_share(new, old) <= MAX_ADDED


def _shifted(segment: Any, offset: float) -> Any:
    words = [dataclasses.replace(w, start=w.start + offset, end=w.end + offset) for w in segment.words or []]
    return dataclasses.replace(segment, start=segment.start + offset, end=segment.end + offset, words=words or segment.words)


def _flat_count(held: List[Any]) -> int:
    """Flat segments in ``held``; the first may be the non-flat segment before the stream."""
    return len(held) - (0 if not held or flat.is_flat(held[0]) else 1)


def _worth(held: List[Any]) -> bool:
    return _flat_count(held) >= flat.MIN_SEGMENTS and held[-1].end - held[0].start <= flat.MAX_SPAN_SEC


def _redecoder(model: Any, audio_path: str, params: dict) -> Callable[[float, float], List[Any]]:
    """A function that decodes a span of the request's audio again, reading only that span.

    Reading the whole file on the first re-decode (a 37-minute episode: ~141 MB of samples, and
    the full ffmpeg decode) cost more than the re-decode itself on CPU.
    """

    def redecode(start: float, end: float) -> List[Any]:
        clip = _decode_audio(audio_path, start, end - start)
        call = {**params, "initial_prompt": flat.STYLE_TEXT, "vad_filter": False}
        call.pop("clip_timestamps", None)
        segments, _ = model.transcribe(clip, **call)
        return [_shifted(segment, start) for segment in segments]

    return redecode


def _decode_audio(audio_path: str, start: float, duration: float) -> Any:
    """``duration`` seconds of the request's audio from ``start``, as 16 kHz samples (ffmpeg seeks; imported when first needed)."""
    return importlib.import_module("modules.inference.pipeline.vad").decode_audio(audio_path, start_offset=start, duration=duration)


def _flush(held: List[Any], redecode: Callable[[float, float], List[Any]]) -> List[Any]:
    """``held`` as it is, or its re-decode when it holds a stream worth one and the re-decode passes."""
    if not _worth(held):
        return held
    start, end = held[0].start, held[-1].end
    try:
        new = redecode(start, end)
    except (RuntimeError, ValueError) as exc:
        logger.warning("[FW] Kept a lowercase stream (the re-decode failed: %s).", exc)
        return held
    if not accepted(new, held):
        logger.info("[FW] Kept a lowercase stream at %.1f-%.1f s (the re-decode didn't pass).", start, end)
        return held
    logger.info("[FW] Re-decoded a lowercase stream at %.1f-%.1f s: %d segments -> %d.", start, end, len(held), len(new))
    return new


def repaired(segments: Iterable[Any], redecode: Callable[[float, float], List[Any]]) -> Iterator[Any]:
    """``segments`` with each lowercase stream decoded again where the re-decode is accepted."""
    held: List[Any] = []
    for segment in segments:
        if flat.is_flat(segment):
            held.append(segment)
            continue
        yield from _flush(held, redecode)
        held = [segment]
    yield from _flush(held, redecode)


#: An auto-detected language below this probability is too unsure to decode a clip in.
MIN_LANGUAGE_PROBABILITY = 0.5


def _language(params: dict, info: Any) -> Optional[str]:
    """The request's language, else the one faster-whisper detected (known before the segments are read), if sure enough."""
    if params.get("language"):
        return params["language"]
    if float(getattr(info, "language_probability", 0.0) or 0.0) >= MIN_LANGUAGE_PROBABILITY:
        return getattr(info, "language", None)
    return None


def wrap(model: Any, audio_path: Any, result: tuple, params: dict) -> tuple:
    """The engine's ``(segments, info)``, with the segments repaired when FW_FLAT_REDECODE is on and a language is known."""
    if not config_intel.FW_FLAT_REDECODE or not isinstance(audio_path, str):
        return result
    segments, info = result
    language = _language(params, info)
    if not language:
        return result
    return repaired(segments, _redecoder(model, audio_path, {**params, "language": language, "multilingual": False})), info
