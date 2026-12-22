"""SHORT_REQUESTS_FIRST through the /asr route: a short upload comes in while one film runs and another waits."""

import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from modules.core import config_short_first
from modules.inference import scheduler
from modules.inference.runtime import model_manager
from tests.integration.concurrency.concurrency_fixtures import create_test_wav_file


@pytest.mark.parametrize(("mode", "expected"), [("off", [5, 4, 2]), ("queue", [5, 2, 4])])
def test_a_short_upload_goes_ahead_of_the_waiting_film(client, monkeypatch, tmp_path, mode, expected):
    """Films of 5 and 4 s and a short one of 2 s. Off is the order today, and the running film isn't interrupted in either."""
    order, answers = [], []
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [{"type": "CPU", "id": "CPU", "name": "Host CPU"}])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", lambda task: None)
    monkeypatch.setattr(config_short_first, "SHORT_REQUESTS_FIRST", mode)
    monkeypatch.setattr(config_short_first, "SHORT_REQUEST_MAX_SEC", 3.0)

    def _send(seconds):
        """One request, sent once the ones before it wait for the unit."""
        path = create_test_wav_file(str(tmp_path / f"{seconds}.wav"), duration_sec=seconds)
        with open(path, "rb") as audio:
            files = {"audio_file": (f"{seconds}.wav", audio.read(), "audio/wav")}
        answers.append(pool.submit(client.post, "/asr?language=en", files=files))
        if seconds != 5:
            with scheduler.STATE.cond:
                assert scheduler.STATE.cond.wait_for(lambda: scheduler.STATE.queued_sessions == len(answers) - 1, timeout=20)

    def _transcribe(path, **_call):
        with wave.open(path, "rb") as wav:
            order.append(wav.getnframes() // wav.getframerate())
        if len(order) == 1:
            _send(4)
            _send(2)
        line = SimpleNamespace(start=0.0, end=1.0, text="a line", words=None)
        return iter([line]), SimpleNamespace(language="en", language_probability=1.0, duration=2.0)

    monkeypatch.setattr(model_manager, "_build_engine", lambda *_: SimpleNamespace(transcribe=_transcribe))
    with ThreadPoolExecutor() as pool:
        _send(5)
        assert answers[0].result(30).status_code == 200
        assert [answer.result(30).status_code for answer in answers] == [200] * 3
    assert order == expected
