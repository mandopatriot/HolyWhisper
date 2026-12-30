"""Mends short forms the decoder bent, and a small "i", in English lines the server lays out (``SUBTITLE_REPAIR_SHORT_FORMS``).

faster-whisper may not write the same three tokens twice in a window, and then comes out with the next best spelling: "don' t",
"don t", "isn'nt", "don´t", "it''s". In a lowercase stretch "i" and "i'm" stay small. Each has one right form, so the list below is closed
and nothing else is touched. The words are mended with the text, so the lines keep their word times. The JSON answer stays as it was
decoded.
"""

from __future__ import annotations

import operator
import re
from typing import Any

from modules.core import config_subtitles

_NEGATED = "don|didn|isn|wasn|couldn|wouldn|shouldn|doesn|hasn|haven|hadn|aren|weren|ain"
_AFTER_APOSTROPHE = r"(?=(?:t|s|m|re|ve|ll|d)\b)"
#: What is written, and what it's replaced with. "can t" and "won t" can be words of their own, so those two need their apostrophe.
#: A capital T is a name's: "Don T. Smith".
_MENDS = (
    (re.compile(rf"\b((?i:{_NEGATED}|can|won))' t\b"), r"\1't"),
    (re.compile(rf"\b((?i:{_NEGATED})) t\b"), r"\1't"),
    (re.compile(rf"\b({_NEGATED}|can|won)(?:'nt|n't)\b", re.IGNORECASE), r"\1't"),
    (re.compile(r"(?<=\w)(?:´{1,2}|'')" + _AFTER_APOSTROPHE, re.IGNORECASE), "'"),
    (re.compile(r"(?<![\w.'´-])i(?=(?:'(?:m|ve|ll|d))?(?![\w.'´-]))"), "I"),
)


def mended(result: dict[str, Any]) -> dict[str, Any]:
    """``result``, or a copy for the subtitle layout with the lines mended that need it."""
    if not config_subtitles.SUBTITLE_REPAIR_SHORT_FORMS:
        return result
    segments = result.get("segments") or []
    new = [_mended_line(segment, result) for segment in segments]
    return result if all(map(operator.is_, segments, new)) else {**result, "segments": new}


def _is_english(segment: dict[str, Any], result: dict[str, Any]) -> bool:
    """By the line's own language where it has one. "i" is a word in other languages."""
    return str(segment.get("language") or result.get("language") or "").lower() in ("en", "english")


def _mended_line(segment: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    text = str(segment.get("text") or "")
    better = _mended_text(text) if _is_english(segment, result) else text
    if better == text:
        return segment
    words = segment.get("words")
    return {**segment, "text": better, **({"words": _mended_words(words)} if words else {})}


def _mended_text(text: str) -> str:
    for wrong, right in _MENDS:
        text = wrong.sub(right, text)
    return text


def _mended_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The words with the same mends. One that a mend joins to the word before it is part of that word."""
    for wrong, right in _MENDS:
        words = _with_mend(words, wrong, right)
    return words


def _with_mend(words: list[dict[str, Any]], wrong: re.Pattern[str], right: str) -> list[dict[str, Any]]:
    line = "".join(str(word.get("word") or "") for word in words)
    for found in reversed(list(wrong.finditer(line))):
        words = _replaced(words, found.start(), found.end(), found.expand(right))
    return words


def _replaced(words: list[dict[str, Any]], start: int, end: int, text: str) -> list[dict[str, Any]]:
    """The words with the letters ``start`` to ``end`` of their line replaced. The first word that has some of them gets the text."""
    kept, at = [], 0
    for word in words:
        spelled = str(word.get("word") or "")
        first, last = max(start - at, 0), min(end - at, len(spelled))
        at += len(spelled)
        if first >= last:
            kept.append(word)
            continue
        spelled, text = spelled[:first] + text + spelled[last:], ""
        if spelled.strip():
            kept.append({**word, "word": spelled})
        else:
            kept[-1] = {**kept[-1], "end": word.get("end", kept[-1].get("end"))}
    return kept
