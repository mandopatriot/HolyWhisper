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

from modules.core import config, engine_registry, whisper_family

MESSAGE = (
    "task=translate isn't available: this server runs large-v3-turbo ({model}), which can only transcribe. "
    "Set ASR_MODEL to a large-v3 model to translate, or request task=transcribe."
)


def checked(params: dict) -> dict:
    """``params`` as they are, or ValueError (the route's 400, with this message) for a translate request the weights can't serve."""
    message = refusal(params)
    if message:
        raise ValueError(message)
    return params


def refusal(params: dict) -> Optional[str]:
    """The 400 message for a translate request the weights can't serve, or None."""
    if not _is_translate(params):
        return None
    turbo = next((model for model in whisper_models() if whisper_family.is_turbo(model)), None)
    return MESSAGE.format(model=turbo) if turbo else None


def _is_translate(params: dict) -> bool:
    """Whether the request asks for translation, however the task is spelled ("Translate", " TRANSLATE ")."""
    return str(params.get("task") or "").strip().lower() == "translate"


def whisper_models() -> list[str]:
    """The Whisper weights of every engine this deployment loads (two on a hybrid host).

    The NeMo engines are left out: their Whisper companion is large-v3, and they route
    translation to it.
    """
    engines = [engine for engine in config.engines_in_use() if not engine_registry.is_nemo_engine(engine)]
    return [str(config.model_id_for_engine(engine) or "") for engine in engines]
