"""A language question while a film is isolated on the processor, in the server's own process. Each needs a place for processor work.

The paused film kept its place, the question waited for it, and both stood until the server was restarted.
"""

import contextlib
import io
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.api.routes import asr, detect
from modules.core import cpu_place, utils
from modules.inference import scheduler
from modules.inference.pipeline import language_detection, preprocessing
from modules.inference.runtime import model_manager
from modules.inference.stopping import JobAbandoned
from tests.inference.pipeline import failing_separator
from tests.polling_helpers import poll_until

HOST = {"id": "CPU", "type": "CPU", "name": "Host CPU"}


@pytest.fixture(name="lock", params=[1, 2], ids=["one place", "two places"])
def fixture_lock(request, monkeypatch):
    """The real lock. A place that is given back twice raises."""
    lock = threading.BoundedSemaphore(request.param)
    monkeypatch.setattr(cpu_place, "_CPU_LOCK", lock)
    return SimpleNamespace(places=request.param, free=lambda: _free(lock), release=lock.release)


def _upload():
    return {"audio_file": ("film.wav", io.BytesIO(b"RIFF" + b"\x00" * 40))}


def _free(lock):
    taken = 0
    while lock.acquire(blocking=False):
        taken += 1
    for _ in range(taken):
        lock.release()
    return taken


@pytest.fixture(name="manager", params=["", "1"], ids=["one thread", "next window ahead"])
def fixture_manager(request, monkeypatch):
    """The unit's real separator manager with a stand-in for the library, in the server's process."""
    monkeypatch.setenv(failing_separator.AHEAD, request.param)
    failing_separator.install(monkeypatch.setattr, lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    monkeypatch.setattr(preprocessing.config, "ISOLATE_PREPROCESSING", False)
    return preprocessing.create_manager(HOST)


@pytest.fixture(name="send")
def fixture_send(manager, monkeypatch, tmp_path):
    """Send a film, and a question while the film's separation runs. Gives their answers, and who didn't get one."""
    mix, clip, waiting = tmp_path / "mix.wav", tmp_path / "clip.wav", tmp_path / "waiting"
    mix.write_bytes(b"RIFF")
    waiting.mkdir()
    monkeypatch.setenv(failing_separator.WAITING, str(waiting))
    monkeypatch.setenv(failing_separator.SETTING, "waits separation any")
    monkeypatch.setattr(utils, "convert_to_wav", lambda *_args, **_kwargs: str(mix))
    monkeypatch.setattr(model_manager.speech_check, "drop_unspoken_stock_phrases", lambda segments, _path: segments)
    monkeypatch.setattr(language_detection, "_step_create_montage", lambda *_: clip.write_bytes(b"RIFF") and str(clip))
    monkeypatch.setattr(language_detection, "_step_run_inference", lambda *_: {"detected_language": "de", "confidence": 0.9})
    line = SimpleNamespace(start=0.0, end=1.0, text=" Hello there", words=None)
    info = SimpleNamespace(language="en", language_probability=0.9, duration=40.0)
    engine = mock.Mock(engine_type="INTEL-WHISPER", model_id="m")
    engine.transcribe.side_effect = lambda *_args, **_kwargs: ([line], info)
    model_manager.PREPROCESSOR_POOL["CPU"] = manager
    model_manager.MODEL_POOL["CPU"] = engine
    scheduler.STATE.engine_initialized = True
    app = FastAPI()
    app.include_router(asr.router)
    app.include_router(detect.router)
    client = TestClient(app)

    def _send(lock):
        with ThreadPoolExecutor() as pool:
            film = pool.submit(client.post, "/asr", params={"language": "en", "clean_audio": "true"}, files=_upload())
            assert poll_until(lambda: any(waiting.iterdir()), 20)
            monkeypatch.delenv(failing_separator.SETTING)
            question = pool.submit(client.post, "/detect-language", files=_upload())
            assert poll_until(scheduler.STATE.unit_sync["CPU"]["pause_requested"].is_set, 20)
            next(waiting.iterdir()).unlink()
            stuck = wait([film, question], timeout=20).not_done
            if stuck:
                lock.release()  # else the test run would hang with them
            return film.result(20), question.result(20), len(stuck)

    return _send


def _assert_both_answered(answers, lock):
    film, question, stuck = answers
    assert stuck == 0
    assert (film.status_code, "Hello there" in film.text, question.json()["detected_language"]) == (200, True, "de")
    assert [step for step, _provider in failing_separator.RAN] == ["load", "separation", "separation"]  # the film's isn't done twice
    assert lock.free() == lock.places


def test_film_and_question_both_get_their_answer(send, lock):
    """The film lends its place for the pause, and takes one again."""
    _assert_both_answered(send(lock), lock)


def test_a_card_whose_isolation_fell_back_to_the_processor(send, manager, lock, monkeypatch):
    """Older Intel graphics and an NPU isolate in the server's process. After a failure there the film takes the same place."""
    monkeypatch.setattr(manager, "_unit", {"id": "NPU", "type": "NPU", "name": "NPU"})
    monkeypatch.setattr(manager, "_device_type", "CPU")
    _assert_both_answered(send(lock), lock)


@pytest.mark.parametrize("ending", [None, JobAbandoned("the client left, or the server stops"), RuntimeError("the pause failed")])
def test_no_place_is_lost_or_given_back_twice(manager, lock, tmp_path, ending):
    """However the pause ends. Without one the film keeps its place from the first piece to the last."""
    film, free = tmp_path / "film.wav", []
    film.write_bytes(b"RIFF")
    manager.preprocess_audio(str(film), force=True, yield_cb=lambda: free.append(lock.free()))
    assert (free[1:-1], lock.free()) == ([lock.places - 1] * 2, lock.places)

    held = []

    def _paused():
        before = lock.free()
        held.append(before)
        cpu_place.lend()
        assert lock.free() == lock.places
        if ending and before < lock.places:
            raise ending

    with contextlib.suppress(JobAbandoned, RuntimeError):
        manager.preprocess_audio(str(film), force=True, yield_cb=_paused)
    if not ending:
        assert held[1:-1] == [lock.places - 1] * 2  # after each pause it has a place again
    assert lock.free() == lock.places
    assert not vars(manager)["_lock"].locked()
