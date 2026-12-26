"""Decode a lowercase stream again on FASTER-WHISPER: three or more segments with no capitals or punctuation.

faster-whisper on the CPU writes the same failure INTEL-WHISPER does (intel_flat_redecode): a run of
segments in one lowercase stream, several speakers' lines run together. With
``FW_FLAT_REDECODE`` on (the default), such a run is decoded again as its own clip, starting one segment
earlier, with a short punctuated style text as ``initial_prompt``, and replaces the run only
when the re-decode passes the same tests as INTEL-WHISPER's (capitals and punctuation back, at
least 80% of the words kept, no line three times, no echo of the style text) and adds no more
than 20% words. Otherwise the original stays.

With ``FLAT_REDECODE_KEEP_WORDS`` (by itself on the processor), a run whose re-decode doesn't pass keeps its
words and times, and takes the capitals and punctuation of the re-decode where both have the same
words (flat_dress). A re-decode that is one long segment, or has no word times, doesn't pass then.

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
from modules.inference.engines import flat_dress
from modules.inference.engines import intel_flat_redecode as flat

logger = logging.getLogger(__name__)

MAX_ADDED = 0.20
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_LETTER_WORD = re.compile(r"[^\W\d_]+")
_ERRORS = (RuntimeError, ValueError, OSError, ImportError)


def _is_flat(segment: Any) -> bool:
    """INTEL-WHISPER's flat test, and at least MIN_WORDS words with letters: a run of numbers isn't a stream."""
    return flat.is_flat(segment) and len(_LETTER_WORD.findall(str(segment.text or ""))) >= flat.MIN_WORDS


def _word_count(items: List[Any]) -> int:
    return sum(len(_WORD.findall(str(item.text or "").lower())) for item in items)


def _added_share(new: List[Any], old: List[Any]) -> float:
    """How many more words the re-decode has than the original, as a share of the original's."""
    before, after = _word_count(old), _word_count(new)
    return (after - before) / before if before else 0.0


def _refusals(new: List[Any], old: List[Any]) -> List[str]:
    """INTEL-WHISPER's tests the re-decode fails, and the one for added words. Never any of its text: this goes to the log."""
    if not new:
        return ["nothing came back"]
    added = _added_share(new, old)
    return flat.refusals(new, old) + ([f"{added:.1%} more words"] if added > MAX_ADDED else [])


def _untimed(new: List[Any], old: List[Any]) -> bool:
    """Whether a segment came back without word times where the original had them."""
    return any(segment.words for segment in old) and not all(segment.words for segment in new)


def _shape_refusals(new: List[Any], old: List[Any]) -> List[str]:
    """What a re-decode may not lose besides words, with FLAT_REDECODE_KEEP_WORDS: the lines of the original, and its word times."""
    if not new:
        return []
    one_line = flat.lost_its_lines(new, old[-1].end - old[0].start, old)
    return ["one segment for the whole stretch"] * one_line + ["no word times"] * _untimed(new, old)


def _written(segment: Any, text: str) -> Any:
    """The segment and its words written as in ``text``."""
    old = segment.words or []
    looks = flat_dress.copied([word.word for word in old], text)
    words = [dataclasses.replace(word, word=look) for word, look in zip(old, looks)]
    return dataclasses.replace(segment, text=text, words=words or segment.words)


def _dressed(old: List[Any], new: List[Any]) -> List[Any]:
    """The old segments with the capitals and punctuation of the new ones: the same words at the same times.

    A good segment before the stream goes through untouched: a word that isn't as in its text costs the line its word times.
    """
    texts = flat.dressed_texts(old, new)
    return [_written(segment, text) if text != segment.text else segment for segment, text in zip(old, texts)]


def _shifted(segment: Any, offset: float) -> Any:
    words = [dataclasses.replace(w, start=w.start + offset, end=w.end + offset) for w in segment.words or []]
    return dataclasses.replace(segment, start=segment.start + offset, end=segment.end + offset, words=words or segment.words)


def _flat_count(held: List[Any]) -> int:
    """Flat segments in ``held``; the first may be the non-flat segment before the stream."""
    return len(held) - (0 if not held or _is_flat(held[0]) else 1)


def _worth(held: List[Any], clips: tuple) -> bool:
    return _flat_count(held) >= flat.MIN_SEGMENTS and not _too_long(held) and _inside_one_clip(held, clips)


def _too_long(held: List[Any]) -> bool:
    return bool(held) and held[-1].end - held[0].start > flat.MAX_SPAN_SEC


def clip_spans(params: dict) -> tuple:
    """The call's ``clip_timestamps`` as ``(start, end)`` pairs; empty when it decoded the whole file."""
    raw = params.get("clip_timestamps")
    if not raw:
        return ()
    values = [float(v) for v in (raw.split(",") if isinstance(raw, str) else raw)]
    return tuple(zip(values[0::2], values[1::2]))


def _inside_one_clip(held: List[Any], clips: tuple) -> bool:
    """With clips, only a stream inside one of them is decoded again: the gap between clips was left out on purpose."""
    if not clips:
        return True
    start, end = held[0].start, held[-1].end
    return any(lo <= start and end <= hi for lo, hi in clips)


def _redecoder(model: Any, audio_path: str, params: dict) -> Callable[[float, float], List[Any]]:
    """A function that decodes a span of the request's audio again, reading only that span.

    Reading the whole file on the first re-decode (a 37-minute episode: ~141 MB of samples, and
    the full ffmpeg decode) cost more than the re-decode itself on CPU.
    """

    prompt = " ".join(part for part in (params.get("initial_prompt"), flat.STYLE_TEXT) if part)

    def redecode(start: float, end: float) -> List[Any]:
        clip = _decode_audio(audio_path, start, end - start)
        call = {**params, "initial_prompt": prompt, "vad_filter": False}
        call.pop("clip_timestamps", None)
        segments, _ = model.transcribe(clip, **call)
        return [_shifted(segment, start) for segment in segments]

    return redecode


def _decode_audio(audio_path: str, start: float, duration: float) -> Any:
    """``duration`` seconds of the request's audio from ``start``, as 16 kHz samples (ffmpeg seeks; imported when first needed)."""
    return importlib.import_module("modules.inference.pipeline.vad").decode_audio(audio_path, start_offset=start, duration=duration)


def _flush(held: List[Any], redecode: Callable[[float, float], List[Any]], clips: tuple, keep_words: bool) -> List[Any]:
    """``held`` as it is, or its re-decode when it holds a stream worth one and the re-decode passes."""
    if not _worth(held, clips):
        return held
    start, end = held[0].start, held[-1].end
    try:
        new = redecode(start, end)
    except _ERRORS as exc:
        logger.warning("[FW] Kept a lowercase stream at %.1f-%.1f s (the re-decode failed: %s).", start, end, exc)
        return held
    if failed := _refusals(new, held) + (_shape_refusals(new, held) if keep_words else []):
        return _refused(held, new, failed, keep_words)
    logger.info("[FW] Re-decoded a lowercase stream at %.1f-%.1f s: %d segments -> %d.", start, end, len(held), len(new))
    return new


def _refused(held: List[Any], new: List[Any], failed: List[str], keep_words: bool) -> List[Any]:
    """The stream after its re-decode didn't pass: as it was, or with FLAT_REDECODE_KEEP_WORDS in the look of ``new``."""
    start, end, why = held[0].start, held[-1].end, ", ".join(failed)
    if keep_words and new and flat.gives_look(new, held):
        told = "[FW] Kept the words of a lowercase stream at %.1f-%.1f s, with the re-decode's capitals and punctuation (%s)."
        logger.info(told, start, end, why)
        return _dressed(held, new)
    logger.info("[FW] Kept a lowercase stream at %.1f-%.1f s (the re-decode didn't pass: %s).", start, end, why)
    return held


def repaired(
    segments: Iterable[Any], redecode: Callable[[float, float], List[Any]], clips: tuple = (), keep_words: bool = False
) -> Iterator[Any]:
    """``segments`` with each lowercase stream decoded again where the re-decode is accepted.

    With ``keep_words`` a stream whose re-decode isn't accepted takes its capitals and punctuation.

    A run is held only while it could still be decoded again: once it passes MAX_SPAN_SEC it is
    let through as it comes, so a consumer never waits longer than that for a segment.
    """
    run = _Run(redecode, clips, keep_words)
    for segment in segments:
        yield from run.take(segment)
    yield from run.finish()


class _Run:
    """The segments held while a lowercase stream may be forming."""

    def __init__(self, redecode: Callable[[float, float], List[Any]], clips: tuple, keep_words: bool) -> None:
        self.redecode, self.clips, self.keep_words = redecode, clips, keep_words
        self.held: List[Any] = []
        self.passing = False

    def take(self, segment: Any) -> List[Any]:
        """The segments ready to go out after ``segment`` arrives."""
        if not _is_flat(segment):
            out = _flush(self.held, self.redecode, self.clips, self.keep_words)
            self.held, self.passing = [segment], False
            return out
        if self.passing:
            return [segment]
        self.held.append(segment)
        if not _too_long(self.held):
            return []
        out, self.held, self.passing = self.held, [], True
        return out

    def finish(self) -> List[Any]:
        """What is still held when the segments end."""
        return _flush(self.held, self.redecode, self.clips, self.keep_words)


#: An auto-detected language below this probability is too unsure to decode a clip in.
MIN_LANGUAGE_PROBABILITY = 0.5


def _language(params: dict, info: Any) -> Optional[str]:
    """The request's language, else the one faster-whisper detected (known before the segments are read), if sure enough."""
    if params.get("language"):
        return params["language"]
    if float(getattr(info, "language_probability", 0.0) or 0.0) >= MIN_LANGUAGE_PROBABILITY:
        return getattr(info, "language", None)
    return None


def wrap(model: Any, audio_path: Any, result: tuple, params: dict, device: str = "") -> tuple:
    """The engine's ``(segments, info)``, with the segments repaired when FW_FLAT_REDECODE is on and a language is known.

    ``device`` is where the model runs, which decides on FLAT_REDECODE_KEEP_WORDS when that isn't set.
    """
    if not config_intel.FW_FLAT_REDECODE or not isinstance(audio_path, str):
        return result
    segments, info = result
    language = _language(params, info)
    if not language:
        return result
    redecode = _redecoder(model, audio_path, {**params, "language": language, "multilingual": False})
    return repaired(segments, redecode, clip_spans(params), config_intel.flat_redecode_keeps_words(device)), info
