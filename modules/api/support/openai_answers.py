"""What the ``/v1/audio/*`` routes answer, in the shapes OpenAI documents. ``/asr`` keeps its own.

OpenAI's ``json`` answer needs only ``text``, the plain transcript. ``verbose_json`` adds ``task``,
``language`` (an English name, ``english``), ``duration``, ``segments`` and, when there are word times,
``words``. Everything else in the server's own JSON stays in both as extra fields, which OpenAI's clients
ignore. A segment has no ``seek``, ``tokens``, ``temperature``, ``avg_logprob``, ``compression_ratio`` or
``no_speech_prob``: not every engine gives them, and a made-up value would read as a real one.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from modules.core import languages, utils

_VERBOSE = "verbose_json"
_DEFAULT = "json"
_FORMATS = frozenset({_DEFAULT, _VERBOSE, "text", "txt", "srt", "vtt", "tsv"})
#: Kana and Han with their full-width punctuation. Thai, Lao, Khmer and Burmese have no spaces between words,
#: but one between sentences, so a line end stays a space there, as in Korean.
_UNSPACED = "\u3001-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff01-\uff9f\U00020000-\U0003ffff"
#: A line end between two of those. The engines often end a Japanese line with a half-width "?" or "!".
_UNSPACED_LINE_END = re.compile(rf"""(?<=[{_UNSPACED}])([!?.,…"')]*)\n(?=[{_UNSPACED}])""")


def serves(path: str) -> bool:
    """Whether ``path`` is one of the OpenAI routes."""
    return "/v1/audio/" in path


def requested_format(path: str, requested: Optional[str]) -> str:
    """The answer's format. Missing means SRT on ``/asr``; on the OpenAI routes missing or unknown means JSON."""
    if not serves(path):
        return requested or "srt"
    return requested if str(requested).lower() in _FORMATS else _DEFAULT


def json_answer(result: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """The JSON body for ``result``, which itself stays unchanged: the task history keeps it, with the SRT as its text."""
    answer = result | {"text": _in_one_line(utils.generate_txt(result))}
    if str(params.get("output_format")).lower() != _VERBOSE:
        return answer
    translated = str(params.get("task")).strip().lower() == "translate"
    return answer | _verbose_fields(result, translated=translated)


def _in_one_line(text: str) -> str:
    """``text`` with a space for each line end, and none between two Japanese or Chinese lines."""
    return _UNSPACED_LINE_END.sub(r"\1", "\n".join(text.splitlines())).replace("\n", " ")


def _verbose_fields(result: dict[str, Any], *, translated: bool) -> dict[str, Any]:
    segments = result.get("segments") or []
    fields = {
        "task": "translate" if translated else "transcribe",
        # A translation's language is the output's, which is always English.
        "language": "english" if translated else _language_name(result.get("language")),
        "duration": result.get("video_duration_sec", 0.0),
        "segments": [segment | {"id": index} for index, segment in enumerate(segments)],
    }
    return fields | _word_list(segments)


def _language_name(code: Optional[str]) -> str:
    return str(languages.LANGUAGES.get(code or "", code or "")).lower()


def _word_list(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """``words``, or nothing when no segment has word times."""
    words = [_word(word) for segment in segments for word in segment.get("words") or ()]
    return {"words": words} if words else {}


def _word(word: dict[str, Any]) -> dict[str, Any]:
    return {"word": str(word["word"] or "").strip(), "start": word["start"], "end": word["end"]}
