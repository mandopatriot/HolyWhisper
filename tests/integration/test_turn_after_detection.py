"""A film sent without a language takes the unit twice: for its language, then for the transcription. The films behind it wait for both."""

import time
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from modules.api.routes import asr
from modules.core import config
from modules.inference import scheduler
from modules.inference.pipeline import language_detection
from modules.inference.runtime import model_manager
from tests.integration.concurrency.concurrency_fixtures import create_test_wav_file
from tests.polling_helpers import poll_until


@pytest.fixture(name="one_unit")
def _one_unit(monkeypatch):
    monkeypatch.setattr(config, "HARDWARE_UNITS", [{"type": "CPU", "id": "CPU", "name": "Host CPU"}])
    monkeypatch.setattr(config, "ENABLE_LD_PREPROCESSING", False)
    monkeypatch.setattr(config, "ENABLE_VOCAL_SEPARATION", False)
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", lambda task: None)
    scheduler.STATE.engine_initialized = True


@pytest.mark.usefixtures("one_unit")
def test_a_film_without_a_language_keeps_its_turn(client, monkeypatch, tmp_path):
    """The film of 5 s runs, 4 s has no language, 2 s came last. The unit is free for a moment after the detection, and 2 s must not take it."""
    order, answers, transcribe = [], [], asr._run_transcription

    def _send(seconds, query="?language=en"):
        path = create_test_wav_file(str(tmp_path / f"{seconds}.wav"), duration_sec=seconds)
        with open(path, "rb") as audio:
            files = {"audio_file": (f"{seconds}.wav", audio.read(), "audio/wav")}
        answers.append(pool.submit(client.post, "/asr" + query, files=files))
        if seconds != 5:
            assert poll_until(lambda: scheduler.STATE.queued_sessions == len(answers) - 1, timeout=20)

    def _slow_way_back(*args, **kwargs):
        if "language" in order:
            time.sleep(0.5)
        return transcribe(*args, **kwargs)

    def _detect(*_):
        order.append("language")
        return {"detected_language": "en"}

    def _transcribe(path, **_):
        with wave.open(path, "rb") as wav:
            order.append(wav.getnframes() // wav.getframerate())
        if len(order) == 1:
            _send(4, "")
            _send(2)
        return iter([SimpleNamespace(start=0.0, end=1.0, text="a line", words=None)]), SimpleNamespace(
            language="en", language_probability=1.0, duration=2.0
        )

    monkeypatch.setattr(language_detection, "_step_create_montage", lambda *_: None)
    monkeypatch.setattr(language_detection, "_step_run_inference", _detect)
    monkeypatch.setattr(asr, "_run_transcription", _slow_way_back)
    monkeypatch.setattr(model_manager, "_build_engine", lambda *_: SimpleNamespace(transcribe=_transcribe))
    with ThreadPoolExecutor() as pool:
        _send(5)
        assert answers[0].result(30).status_code == 200
        assert [answer.result(30).status_code for answer in answers] == [200] * 3
    assert order == [5, "language", 4, 2]


@pytest.mark.usefixtures("one_unit")
def test_a_film_that_is_done_with_the_unit_holds_nobody_up(monkeypatch):
    """Only the detection ahead of a transcription keeps the place. After the transcription the next film starts while this one is written."""
    monkeypatch.setattr(model_manager, "MODEL_POOL", {"CPU": SimpleNamespace()})
    monkeypatch.setattr(model_manager, "PREPROCESSOR_POOL", {"CPU": SimpleNamespace()})

    def _status_after(scope):
        with scheduler.early_task_registration(filename="film"):
            with scope, model_manager.model_lock_ctx():
                pass
            return next(iter(scheduler.STATE.task_registry.values()))["status"]

    assert _status_after(scheduler.takes_unit_again()) == "initializing"
    assert _status_after(scheduler.stage_only()) == "post-processing"
