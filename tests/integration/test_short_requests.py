"""SHORT_REQUESTS_FIRST through the routes: what comes in while one film runs, and who gets the unit next."""

import importlib
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import config_short_first
from modules.inference import scheduler
from modules.inference.runtime import model_manager
from tests.integration.concurrency.concurrency_fixtures import create_test_wav_file
from tests.polling_helpers import poll_until

#: Seconds of audio. A subtitle client's piece of 120 s arrives a little longer than asked for, and a film of 131 s is just over the limit.
PIECE, FILM = 120.14, 131


@pytest.fixture(name="mode", params=["", "off"], ids=["nothing set", "off"])
def _mode(request, monkeypatch):
    """SHORT_REQUESTS_FIRST as the environment has it. SHORT_REQUEST_MAX_SEC isn't set."""
    monkeypatch.delenv("SHORT_REQUEST_MAX_SEC", raising=False)
    monkeypatch.setenv("SHORT_REQUESTS_FIRST", request.param)
    importlib.reload(config_short_first)
    yield request.param
    monkeypatch.undo()
    importlib.reload(config_short_first)


@pytest.fixture(name="serve")
def _serve(client, monkeypatch, tmp_path):
    """Send ``waiting`` one after the other while a film of 140 s runs on the only unit. Who got the unit, in this order."""
    order, answers = [], []
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [{"type": "CPU", "id": "CPU", "name": "Host CPU"}])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr("modules.inference.pipeline.vad.decode_audio", lambda *_args, **_kwargs: np.zeros(16000 * 40, dtype=np.float32))
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", lambda task: None)
    line = SimpleNamespace(start=0.0, end=1.0, text="a line", words=None)
    info = SimpleNamespace(language="en", language_probability=1.0, duration=2.0)

    def _run(waiting):
        def _in_line():
            """A detection isn't counted as queued, it asks the running film to pause."""
            return scheduler.STATE.queued_sessions + scheduler.STATE.priority_requests

        def _send(job):
            route, seconds = ("/detect-language", 40) if job == "detection" else ("/asr?language=en", job)
            path = create_test_wav_file(str(tmp_path / f"{len(answers)}.wav"), duration_sec=seconds)
            with open(path, "rb") as audio:
                files = {"audio_file": (f"{len(answers)}.wav", audio.read(), "audio/wav")}
            answers.append(pool.submit(client.post, route, files=files))

        def _transcribe(path, **_call):
            with wave.open(path, "rb") as wav:
                order.append(wav.getnframes() / wav.getframerate())
            if len(order) == 1:
                for job in waiting:
                    _send(job)
                    assert poll_until(lambda: _in_line() == len(answers) - 1, timeout=20)
            return iter([line]), info

        def _detect(*_args, **_kwargs):
            order.append("detection")
            return {"detected_language": "en", "language": "en", "language_code": "en", "confidence": 0.9, "all_probabilities": {"en": 0.9}}

        monkeypatch.setattr(model_manager, "run_language_detection_core", _detect)
        monkeypatch.setattr(model_manager, "_build_engine", lambda *_: SimpleNamespace(transcribe=_transcribe))
        with ThreadPoolExecutor() as pool:
            _send(140)
            assert answers[0].result(60).status_code == 200
            assert {answer.result(60).status_code for answer in answers} == {200}
        assert order[0] == 140
        return order[1:]

    return _run


def test_a_short_upload_goes_ahead_of_the_waiting_film(serve, mode):
    """Also with nothing set. The running film isn't interrupted in either mode."""
    assert serve([FILM, PIECE]) == ([FILM, PIECE] if mode == "off" else [PIECE, FILM])


def test_a_film_starts_after_three_short_ones(serve, mode):
    """However many are waiting, so a film can't wait for good."""
    pieces = [100, 101, 102, 103]
    assert serve([FILM, *pieces]) == ([FILM, *pieces] if mode == "off" else [100, 101, 102, FILM, 103])


def test_a_language_detection_is_still_the_next_one(serve, mode):
    """Bazarr's detections come before every transcription: the running film pauses for one, then goes on, then the line does."""
    waiting = [FILM, PIECE] if mode == "off" else [PIECE, FILM]
    assert serve([FILM, PIECE, "detection"]) == ["detection", 140, *waiting]
