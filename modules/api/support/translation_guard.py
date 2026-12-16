"""Refuse ``task=translate`` when the Whisper weights in use cannot translate.

large-v3-turbo was fine-tuned on transcription only. Asked to translate, it returns the
source language, and the response would label that as English: Bazarr's whisper provider sends
``task=translate`` when it wants English subtitles for audio in another language. Turbo is the
default on the CPU and on INTEL-WHISPER, so until a translate request can run on large-v3
instead, the request is refused with a 400 that says why, never answered in the wrong
language.
"""

from __future__ import annotations

from typing import Optional

from modules.core import whisper_family

MESSAGE = (
    "task=translate isn't available: this server runs large-v3-turbo, which can only transcribe. "
    "Set ASR_MODEL to a large-v3 model to translate, or request task=transcribe."
)


def checked_for_translation(params: dict) -> dict:
    """``params`` as they are, or ValueError (the route's 400, with this message) for a translate request the weights can't serve."""
    message = refusal(params)
    if message:
        raise ValueError(message)
    return params


def refusal(params: dict) -> Optional[str]:
    """The 400 message for a translate request the weights can't serve, or None.

    The message names the model family only, never the weights' path, which can be a server directory.
    """
    if not _is_translate(params):
        return None
    return MESSAGE if whisper_family.turbo_model_in_use() else None


def _is_translate(params: dict) -> bool:
    """Whether the request asks for translation, however the task is spelled ("Translate", " TRANSLATE ")."""
    return str(params.get("task") or "").strip().lower() == "translate"
