"""Mends short forms the decoder bent, and a small "i", in English lines the server lays out (``SUBTITLE_REPAIR_SHORT_FORMS``).

faster-whisper may not write the same three tokens twice in a window, and then comes out with the next best spelling: "don' t",
"don t", "isn'nt", "don´t", "it''s". In a lowercase stretch "i" and "i'm" stay small. Each has one right form, so the list below is closed
and nothing else is touched. It's done on the finished cues, so a mend changes letters and never a time or a line break. The JSON answer
stays as it was decoded.
"""

from __future__ import annotations

import re
from typing import Any

from modules.core import config_subtitles

_NEGATED = "don|didn|isn|wasn|couldn|wouldn|shouldn|doesn|hasn|haven|hadn|aren|weren|ain"
_AFTER_APOSTROPHE = r"(?=(?:t|s|m|re|ve|ll|d)\b)"
#: What is written, and what it's replaced with. "can t" and "won t" can be words of their own, so those two need their apostrophe.
#: A capital T is a name's: "Don T. Smith". An "i" in quotes, in brackets or beside a stroke is the letter.
_MENDS = (
    (re.compile(rf"\b((?i:{_NEGATED}|can|won))' t\b(?!-)"), r"\1't"),
    (re.compile(rf"\b((?i:{_NEGATED})) t\b(?!-)"), r"\1't"),
    (re.compile(rf"\b((?i:{_NEGATED}|can|won))(?:'nt|n't)\b"), r"\1't"),
    (re.compile(r"(?<=\w)(?:´{1,2}|'')" + _AFTER_APOSTROPHE, re.IGNORECASE), "'"),
    (re.compile(r"(?<![\w.'´‘/<-])i(?=(?:'(?:m|ve|ll|d))?(?![\w.'´\"”)/>-]))"), "I"),
)


def mended(cues: list[dict[str, Any]], language: str | None) -> list[dict[str, Any]]:
    """The finished cues of an answer in ``language``, each with its text mended. Their times and line breaks stay."""
    if not config_subtitles.SUBTITLE_REPAIR_SHORT_FORMS:
        return cues
    return [{**cue, "text": _mended_text(cue["text"])} if is_english(cue, language) else cue for cue in cues]


def is_english(cue: dict[str, Any], language: str | None) -> bool:
    """By the line's own language where it has one. "i" is a word in other languages."""
    return str(cue.get("language") or language or "").lower() in ("en", "english")


def _mended_text(text: str) -> str:
    for wrong, right in _MENDS:
        text = wrong.sub(right, text)
    return text
