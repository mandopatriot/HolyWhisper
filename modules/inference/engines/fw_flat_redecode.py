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

And only then an English run that is longer than MAX_SPAN_SEC, or has only one or two segments but LONG_RUN_SEC
of speech, is decoded again too (_LongRun), in pieces of whole segments with at most MAX_SPAN_SEC of speech
each. A piece never replaces words, it only gives them capitals and punctuation. Not in other languages: the style
text is English, and long runs weren't measured there. And only where the VAD left the pauses out, as it does in
a piece as well: a call with its own VAD, or one that decodes the clips a VAD found (:data:`ONLY_SILENCE_BETWEEN`).

Segments stream through one at a time: one segment is held back while it could start a stream,
so a caller that stops reading early still gets every segment it was handed. An auto-language
request uses the language faster-whisper detected (known before the segments are read) when its
probability is at least 0.5; below that the streams are left alone.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import logging
import re
from typing import Any, Callable, Iterable, Iterator, List, Optional

from modules.core import config_intel
from modules.inference.engines import flat_dress
from modules.inference.engines import intel_flat_redecode as flat
from modules.inference.engines.worker_runtime import before_next_piece

logger = logging.getLogger(__name__)

MAX_ADDED = 0.20
#: The transcribe keyword of a call whose clips have nothing but the VAD's silence between them: the rest of a paused whole-file
#: decode, or a file in one language decoded by its speech regions. With FLAT_REDECODE_KEEP_WORDS it is repaired as a whole-file
#: call with the VAD on would be.
ONLY_SILENCE_BETWEEN = "only_silence_between_clips"
#: Where a long run is decoded again in pieces, and the speech that makes one of fewer than MIN_SEGMENTS segments long.
LONG_RUN_LANGUAGES = ("en",)
LONG_RUN_SEC = 10.0
#: The pieces of one call have at most this share of its length in speech, and one full piece fits in any file: 15% of two minutes is 18 s.
LIMIT_SHARE = 0.15
#: A word and the pause after it count as this much speech at most.
MAX_WORD_SEC = 1.5
#: A piece with fewer words in a second of speech, a song or slow single lines, costs too much for the few lines it brings.
MIN_WORDS_PER_SEC = 1.8
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_LETTER_WORD = re.compile(r"[^\W\d_]+")
_ERRORS = (RuntimeError, ValueError, OSError, ImportError)
#: A fault in our own checks of a re-decode. They decode nothing, so no stop, lost worker or full card comes from there.
_FAULTS = (TypeError, ValueError, AttributeError, LookupError, ArithmeticError)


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


def _speech(item: Any) -> float:
    """Seconds of speech in ``item``: its words without the long pauses, or its whole length without word times."""
    if not item.words:
        return item.end - item.start
    times = [*(word.start for word in item.words), item.end]
    return sum(min(after - before, MAX_WORD_SEC) for before, after in zip(times, times[1:]))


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


def _redecoder(model: Any, audio_path: str, params: dict) -> Callable[..., List[Any]]:
    """A function that decodes a span of the request's audio again, reading only that span.

    ``piece`` is for a part of a long run: the VAD takes the pauses out, as it did for the whole file, and
    a line the decoder times past the span, where the next part begins, is left out.

    Reading the whole file on the first re-decode (a 37-minute episode: ~141 MB of samples, and
    the full ffmpeg decode) cost more than the re-decode itself on CPU.
    """

    prompt = " ".join(part for part in (params.get("initial_prompt"), flat.STYLE_TEXT) if part)

    def redecode(start: float, end: float, piece: bool = False) -> List[Any]:
        clip = _decode_audio(audio_path, start, end - start)
        call = {**params, "initial_prompt": prompt, "vad_filter": piece}
        for ours in ("clip_timestamps", ONLY_SILENCE_BETWEEN):
            call.pop(ours, None)
        segments, _ = model.transcribe(clip, **call)
        return [_shifted(segment, start) for segment in segments if not piece or start + segment.start < end]

    return redecode


def _decode_audio(audio_path: str, start: float, duration: float) -> Any:
    """``duration`` seconds of the request's audio from ``start``, as 16 kHz samples (ffmpeg seeks; imported when first needed)."""
    return importlib.import_module("modules.inference.pipeline.vad").decode_audio(audio_path, start_offset=start, duration=duration)


def _again(held: List[Any], redecode: Callable[[float, float], List[Any]]) -> Optional[List[Any]]:
    """The re-decode of ``held``, or None when it failed."""
    start, end = held[0].start, held[-1].end
    try:
        return redecode(start, end)
    except _ERRORS as exc:
        logger.warning("[FW] Kept a lowercase stream at %.1f-%.1f s (the re-decode failed: %s).", start, end, exc)
        return None


def _flush(held: List[Any], redecode: Callable[..., List[Any]], clips: tuple, keep_words: bool) -> List[Any]:
    """``held`` as it is, or its re-decode when it holds a stream worth one and the re-decode passes."""
    new = _again(held, redecode) if _worth(held, clips) else None
    return held if new is None else _checked(held, new, functools.partial(_replaced, keep_words=keep_words))


def _checked(held: List[Any], new: List[Any], check: Callable[[List[Any], List[Any]], List[Any]]) -> List[Any]:
    """What ``check`` makes of ``held`` and its re-decode, or ``held`` as it was: a fault in the check is no reason to lose the job."""
    try:
        return check(held, new)
    except _FAULTS as exc:  # only the error's kind: its message may hold a line's text
        start, end = held[0].start, held[-1].end
        logger.warning("[FW] Kept the lines at %.1f-%.1f s (checking their re-decode failed: %s).", start, end, type(exc).__name__)
        return held


def _replaced(held: List[Any], new: List[Any], keep_words: bool) -> List[Any]:
    """The re-decode of a stream when it passes, else what :func:`_refused` leaves."""
    start, end = held[0].start, held[-1].end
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


def _in_its_look(run: List[Any], redecode: Callable[..., List[Any]]) -> List[Any]:
    """A piece of a long run with the capitals and punctuation of its re-decode, or as it was. It keeps its words either way."""
    new = _again(run, functools.partial(redecode, piece=True))
    return run if new is None else _checked(run, new, _looking_like)


def _looking_like(run: List[Any], new: List[Any]) -> List[Any]:
    """``run`` in the look of its re-decode, when that has enough of it."""
    start, end = run[0].start, run[-1].end
    if not flat.gives_look(new, run):
        logger.info("[FW] Kept a piece of a long lowercase run at %.1f-%.1f s (the re-decode can't give its capitals).", start, end)
        return run
    logger.info("[FW] A piece of a long lowercase run at %.1f-%.1f s has the re-decode's capitals and punctuation now.", start, end)
    return _dressed(run, new)


def repaired(
    segments: Iterable[Any],
    redecode: Callable[..., List[Any]],
    clips: tuple = (),
    keep_words: bool = False,
    limit: Optional[float] = None,
) -> Iterator[Any]:
    """``segments`` with each lowercase stream decoded again where the re-decode is accepted.

    With ``keep_words`` a stream whose re-decode isn't accepted takes its capitals and punctuation.

    A run is held only while it could still be decoded again: once it passes MAX_SPAN_SEC it is
    let through as it comes, so a consumer never waits longer than that for a segment. With a ``limit``,
    the seconds of speech that may go into pieces of long runs, those take capitals and punctuation in pieces.
    A consumer then waits while a piece gathers, up to MAX_SPAN_SEC of speech with its pauses, and is decoded again.
    """
    run = _Run(redecode, clips, keep_words) if limit is None else _LongRun(redecode, clips, limit)
    for segment in segments:
        yield from run.take(segment)
    yield from run.finish()


class _Run:
    """The segments held while a lowercase stream may be forming."""

    def __init__(self, redecode: Callable[..., List[Any]], clips: tuple, keep_words: bool) -> None:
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


class _LongRun(_Run):
    """Also decodes again what _Run leaves alone, for its look: a run past MAX_SPAN_SEC, and one or two long segments."""

    def __init__(self, redecode: Callable[..., List[Any]], clips: tuple, limit: float) -> None:
        super().__init__(redecode, clips, keep_words=True)
        self.limit = limit
        self.cut = False  # whether a piece of this run has gone out already

    def take(self, segment: Any) -> List[Any]:
        """The segments ready to go out after ``segment`` arrives: at most one piece is decoded for them."""
        out = self._ready(segment)
        if not out:  # a worker looks for a cancel between the segments it sends, and its parent ends it after 30 s without an answer
            before_next_piece(1)
        return out

    def _ready(self, segment: Any) -> List[Any]:
        if not _is_flat(segment):
            out, self.held, self.cut = self.finish(), [segment], False
            return out
        out: List[Any] = []
        if (run := self._run()) and sum(map(_speech, [*run, segment])) > flat.MAX_SPAN_SEC:
            self.cut = True
            out, self.held = self._piece(), []
        self.held.append(segment)
        return out

    def finish(self) -> List[Any]:
        """What is still held: a short run goes the usual way, the rest of a long one is its last piece."""
        return self._piece() if self.cut or not _worth(self.held, self.clips) else super().finish()

    def _run(self) -> List[Any]:
        """The lowercase segments held, without the line before them."""
        before = len(self.held) - _flat_count(self.held)
        return self.held[before:]

    def _piece(self) -> List[Any]:
        """What is held, its lowercase segments decoded again when that's worth it and the limit has room."""
        run = self._run()
        speech = sum(map(_speech, run))
        if not self._is_long(run, speech) or speech > min(self.limit, flat.MAX_SPAN_SEC):
            return self.held
        before_next_piece(1)  # ends a worker's stream here when its job was paused or cancelled while the run gathered
        self.limit -= speech
        return self.held[: -len(run)] + _in_its_look(run, self.redecode)

    def _is_long(self, run: List[Any], speech: float) -> bool:
        """Part of a long run or one by itself, and dense enough to be talk."""
        return (self.cut or len(run) >= flat.MIN_SEGMENTS or speech >= LONG_RUN_SEC) and _word_count(run) >= MIN_WORDS_PER_SEC * speech


#: An auto-detected language below this probability is too unsure to decode a clip in.
MIN_LANGUAGE_PROBABILITY = 0.5


def _language(params: dict, info: Any) -> Optional[str]:
    """The request's language, else the one faster-whisper detected (known before the segments are read), if sure enough."""
    if params.get("language"):
        return params["language"]
    if float(getattr(info, "language_probability", 0.0) or 0.0) >= MIN_LANGUAGE_PROBABILITY:
        return getattr(info, "language", None)
    return None


def _limit(params: dict, language: str, info: Any) -> Optional[float]:
    """Seconds of speech the pieces of one call may have in all; None where long runs stay as they are."""
    if language not in LONG_RUN_LANGUAGES or not _without_pauses(params):
        return None
    begins = next(iter(clip_spans(params)), (0.0, 0.0))[0]  # after a pause only the rest counts
    return max(LIMIT_SHARE * (float(getattr(info, "duration", 0.0) or 0.0) - begins), flat.MAX_SPAN_SEC)


def _without_pauses(params: dict) -> bool:
    """Whether a VAD left the pauses out of what the call decoded."""
    return bool(params.get(ONLY_SILENCE_BETWEEN) or (params.get("vad_filter") and not params.get("clip_timestamps")))


def _apart(params: dict, keep_words: bool) -> tuple:
    """The clips a run may not cross. None where there is only silence between them: a whole-file decode's runs cross that too.

    Without ``keep_words``, as on a card, they stay apart: there a second decode replaces the lines, and one across clips can lose one.
    """
    return () if keep_words and params.get(ONLY_SILENCE_BETWEEN) else clip_spans(params)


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
    keep_words = config_intel.flat_redecode_keeps_words(device)
    limit = _limit(params, language, info) if keep_words else None
    return repaired(segments, redecode, _apart(params, keep_words), keep_words, limit), info
