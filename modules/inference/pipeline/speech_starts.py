"""When somebody starts to speak again, from the speech scan a decode runs anyway. No scan is added.

The subtitle layout keeps a line up a little beyond its last word, but not into new speech. The scan's
regions can't tell it where that is: they're cut at half a second of silence, and new speech mostly comes
after less. faster-whisper's detector gives a value for every 32 ms and drops them once it has the regions,
so :func:`begin` puts a listener on the detector.

The times go from the engine's worker to the server in the decode's ``info`` event and wait in the request's
``THREAD_CONTEXT``. They are never part of the result, so neither the JSON answer nor the history has them.
"""

import functools
import importlib
import logging
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from modules.core import utils

logger = logging.getLogger(__name__)

_RATE = 16000
STEP_SEC = 512 / _RATE
#: Speech at a value of at least 0.5, silence under 0.35. New speech comes after two silent steps (64 ms) or more.
_SPEECH, _SILENCE, _SILENT_STEPS = 0.5, 0.35, 2
_WARNED: list[bool] = []


def begin(engine_type: str = "") -> None:
    """Forget the last decode's times and listen to this process's detector, if it can be reached. ``engine_type`` decodes."""
    utils.THREAD_CONTEXT.speech_starts = None
    utils.THREAD_CONTEXT.speech_starts_engine = engine_type
    try:
        detector = importlib.import_module("faster_whisper.vad")
    except ImportError:
        return
    get_model = getattr(detector, "get_vad_model", None)
    if callable(get_model):
        detector.get_vad_model = get_model if hasattr(get_model, "listens") else _listener(get_model)
    elif not _WARNED:
        _WARNED.append(True)
        logger.warning("[VAD] faster_whisper.vad.get_vad_model is gone, so subtitle lines may stay up into new speech.")


def _listener(get_model: Callable[[], Any]) -> Callable[[], Any]:
    def get_vad_model() -> Any:
        return functools.partial(_listened, get_model())

    get_vad_model.listens = True
    return get_vad_model


def _listened(model: Any, audio: Any, *args: Any, **kwargs: Any) -> Any:
    values = model(audio, *args, **kwargs)
    steps = np.ravel(values).tolist()
    note((len(audio) / _RATE, starts_in(steps), voiced_in(steps)))
    return values


def starts_in(values: Iterable[float]) -> list[float]:
    """The seconds at which speech starts after a silence, from the detector's value for each 32 ms."""
    starts, silent = [], 0
    for step, value in enumerate(values):
        if value >= _SPEECH and silent >= _SILENT_STEPS:
            starts.append(round(step * STEP_SEC, 3))
        silent = _silent_steps(silent, value)
    return starts


def voiced_in(values: Iterable[float]) -> list[list[int]]:
    """The runs of speech in the detector's steps, each as ``[first step, step after the last]``."""
    runs: list[list[int]] = []
    for step, value in enumerate(values):
        if value < _SPEECH:
            continue
        if runs and runs[-1][1] == step:
            runs[-1][1] = step + 1
        else:
            runs.append([step, step + 1])
    return runs


def _silent_steps(before: int, value: float) -> int:
    """Silent steps up to here. A value between silence and speech doesn't end a silence that is long enough."""
    if value < _SILENCE:
        return before + 1
    return before if value < _SPEECH and before >= _SILENT_STEPS else 0


def note(found: Any) -> None:
    """Keep ``(seconds of audio, starts, voiced)`` of the longest audio: a slice of the film counts from its own beginning."""
    kept = heard()
    if found and (kept is None or found[0] >= kept[0]):
        utils.THREAD_CONTEXT.speech_starts = (found[0], found[1], found[2])


def heard() -> tuple[float, list[float], list[list[int]]] | None:
    """What :func:`note` kept for this request, or None when no scan was heard."""
    return getattr(utils.THREAD_CONTEXT, "speech_starts", None)


def engine() -> str:
    """The engine whose decode the times are from, or "" when that isn't known."""
    return getattr(utils.THREAD_CONTEXT, "speech_starts_engine", "")


def times() -> list[float]:
    """The starts for the subtitle layout, empty when none were heard."""
    return (heard() or (0.0, [], []))[1]
