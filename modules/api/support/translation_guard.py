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

from modules.api.support.client_errors import ClientError
from modules.core import config, whisper_family
from modules.inference.runtime import translation_swap

MESSAGE = (
    "task=translate isn't available: this server runs large-v3-turbo, which can only transcribe, and can't swap to "
    "large-v3 for it here (TRANSLATE_WITH_LARGE_V3=false, or an engine without the swap). "
    "Set ASR_MODEL to a large-v3 model to translate, or request task=transcribe."
)


def checked_for_translation(params: dict) -> dict:
    """``params`` as they are, or ClientError (the route's 400, with this message) for a translate request the weights can't serve."""
    message = refusal(params)
    if message:
        raise ClientError(message)
    return params


def refusal(params: dict) -> Optional[str]:
    """The 400 message for a translate request no engine in use can serve, or None.

    A unit on large-v3-turbo serves it by swapping to large-v3 for the request
    (translation_swap); only turbo weights with no swap are refused. The message names the
    model family only, never the weights' path, which can be a server directory.
    """
    if not _is_translate(params):
        return None
    return MESSAGE if _unserved_turbo() else None


def _unserved_turbo() -> bool:
    """Whether any engine in use runs turbo weights that can't swap to large-v3."""
    for engine in config.engines_in_use():
        model = str(config.model_id_for_engine(engine) or "")
        if whisper_family.is_turbo(model) and not translation_swap.swappable(engine, model):
            return True
    return False


def _is_translate(params: dict) -> bool:
    """Whether the request asks for translation, however the task is spelled ("Translate", " TRANSLATE ")."""
    return str(params.get("task") or "").strip().lower() == "translate"
