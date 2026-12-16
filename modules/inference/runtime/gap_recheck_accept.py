"""Whether a gap's re-decoded text is kept (gap_recheck): the engine-neutral tests.

Each test is about invented text, the reason the gap filler treats decoded spans as covered:
- the text lies mostly inside the gap, not in the context pad around it;
- it is not a loop (compression ratio) or a known hallucination phrase, and not only stock
  phrases ("Thank you.") with no Silero speech under them, as speech_check rules;
- it does not echo the line before or after it, or the prompt (the decoder repeating them);
- its words per second are plausible for speech.

faster-whisper's per-segment ``avg_logprob`` and ``no_speech_prob`` don't reach these segments,
and OpenVINO GenAI has none per segment, so neither engine uses them here (the proposal's option A).
"""

from __future__ import annotations

import re

from modules.core import constants
from modules.inference.pipeline import post_processing, speech_check

KEPT = "kept"
#: At least this share of the text's time inside the gap.
MIN_IN_GAP = 0.6
#: Gap text is short, so its loop limit is Whisper's own 2.4, not the transcript-wide filter's.
MAX_COMPRESSION = 2.4
#: Below this share of its words in the neighbouring line.
MAX_ECHO = 0.5
MIN_WORDS_PER_SEC = 0.5
MAX_WORDS_PER_SEC = 6.0
_WORD = re.compile(r"[\w']+")


def verdict(segments: list, gap: tuple, neighbours: tuple, speech: list = ()) -> str:
    """``kept``, or the name of the first test the candidate's ``segments`` fail.

    ``gap`` is ``(start, end)`` in the file; ``neighbours`` the texts of the lines before and after
    it (and the prompt); ``speech`` Silero's ``(start, end)`` speech around the gap.
    """
    text = _joined(segments)
    words = _words(text)
    if not words:
        return "no text"
    checks = (
        ("outside the gap", _in_gap(segments, gap) >= MIN_IN_GAP),
        ("loop", post_processing.compression_ratio(text) <= MAX_COMPRESSION),
        ("stock phrase", not _is_invented(segments, text, speech)),
        ("echo", _echo(words, neighbours) < MAX_ECHO),
        ("words per second", MIN_WORDS_PER_SEC <= len(words) / max(_inside(segments, gap), 0.1) <= MAX_WORDS_PER_SEC),
    )
    failed = [name for name, passed in checks if not passed]
    return failed[0] if failed else KEPT


def _joined(segments: list) -> str:
    return " ".join(_text(seg) for seg in segments).strip()


def _text(segment: dict) -> str:
    return str(segment.get("text") or "").strip()


def _words(text: str) -> list:
    return _WORD.findall(text.lower())


def _span(segments: list) -> float:
    return sum(max(0.0, float(s["end"]) - float(s["start"])) for s in segments)


def _in_gap(segments: list, gap: tuple) -> float:
    return _inside(segments, gap) / max(_span(segments), 1e-6)


def _inside(segments: list, gap: tuple) -> float:
    """Seconds of the segments inside the gap: what's left once they are clipped to it, as they will be."""
    return sum(max(0.0, min(float(s["end"]), gap[1]) - max(float(s["start"]), gap[0])) for s in segments)


def _is_invented(segments: list, text: str, speech: list) -> bool:
    """A known hallucination phrase anywhere, or nothing but stock phrases with no speech under any of them."""
    return _has_hallucination(text) or _only_unheard_stock(segments, speech)


def _has_hallucination(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in constants.HALLUCINATION_PHRASES)


def _only_unheard_stock(segments: list, speech: list) -> bool:
    return all(_unheard_stock(seg, speech) for seg in segments if _text(seg))


def _unheard_stock(segment: dict, speech: list) -> bool:
    return speech_check.is_stock_phrase(segment) and not _heard(segment, speech)


def _heard(segment: dict, speech: list) -> bool:
    return any(end > float(segment["start"]) and start < float(segment["end"]) for start, end in speech)


def _echo(words: list, neighbours: tuple) -> float:
    """The largest share of ``words`` found in any one neighbouring text (the lines either side, the prompt)."""
    return max((_shared(words, set(_words(other or ""))) for other in neighbours), default=0.0)


def _shared(words: list, theirs: set) -> float:
    return sum(1 for word in words if word in theirs) / len(words)
