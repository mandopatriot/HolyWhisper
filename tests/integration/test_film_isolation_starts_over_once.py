"""A film whose vocal isolation runs in the worker process starts over for a language question once at most.

The next question waits for the unit. With one every minute the film never got through. Routes, scheduler and worker processes are the real
ones, the model is a stand-in.
"""

import asyncio
import io
import itertools
import logging
import multiprocessing
import os
import shutil
import signal
import sys
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from modules.api.routes import asr, detect, system
from modules.core import config, utils
from modules.inference import scheduler
from modules.inference.pipeline import language_detection, preprocessing, preprocessing_worker
from modules.inference.pipeline.preprocessing import isolated
from modules.inference.runtime import model_manager, resumable_decode
from tests.inference.pipeline import failing_separator
from tests.polling_helpers import poll_until

FIRST, SECOND = "cuda:0", "cuda:1"
WORKERS = {FIRST: "uvr-cuda-worker", SECOND: "uvr-cuda-1-worker"}
FILM = {"language": "en", "clean_audio": "true"}


@pytest.fixture(name="server", params=[[FIRST]], ids=lambda units: f"{len(units)} unit")
def fixture_server(request, monkeypatch, tmp_path):
    """``send`` gives the future answer. ``ran`` has what ran on which unit, in order: "film", "question" and "lines".

    Every separation waits in its worker until ``go_on`` ends the wait on the unit that is named.
    """
    waiting, sound = tmp_path / "waiting", tmp_path / "sound.wav"
    waiting.mkdir()
    with wave.Wave_write(str(sound)) as out:  # real sound: a film that paused goes on with a cut piece of it
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(2 * 2 * 16000))
    failing_separator.install(monkeypatch.setattr, lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    monkeypatch.setenv(failing_separator.WAITING, str(waiting))
    monkeypatch.setenv(failing_separator.SETTING, "waits separation any")
    monkeypatch.setattr(preprocessing_worker, "worker_main", failing_separator.worker_main)
    monkeypatch.setattr(config, "ISOLATE_PREPROCESSING", True)
    monkeypatch.setattr(config, "ENABLE_LD_PREPROCESSING", True)
    units = [{"id": unit_id, "type": "CUDA", "name": f"Card {unit_id}"} for unit_id in request.param]
    monkeypatch.setattr(config, "HARDWARE_UNITS", units)
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    state = SimpleNamespace(ran=[], history=[], left=set(), decode=threading.Event(), waiting=waiting, sound=sound)
    state.decode.set()
    copies = itertools.count()

    def _copy(*_args, **_kwargs):
        """A job removes its own copy at its end."""
        return shutil.copy(sound, tmp_path / f"copy-{next(copies)}.wav").as_posix()

    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", state.history.append)

    separate = vars(isolated.IsolatedPreprocessor)["_separate_once"]

    def _separate(manager, audio_path, force, yield_cb, stage):
        state.ran.append(({"Vocal Separation": "film", "Vocal Isolation": "question"}[stage], manager.device_id))
        return separate(manager, audio_path, force, yield_cb, stage)

    def _engine(unit_id):
        def _transcribe(_path, **_kwargs):
            state.ran.append(("lines", unit_id))
            assert state.decode.wait(20)
            info = SimpleNamespace(language="en", language_probability=0.9, duration=40.0)
            return [SimpleNamespace(start=0.0, end=1.0, text=" Hello there", words=None)], info

        return SimpleNamespace(engine_type="INTEL-WHISPER", model_id="m", transcribe=_transcribe)

    monkeypatch.setattr(isolated.IsolatedPreprocessor, "_separate_once", _separate)
    for unit in units:
        monkeypatch.setitem(model_manager.PREPROCESSOR_POOL, unit["id"], preprocessing.create_manager(unit))
        monkeypatch.setitem(model_manager.MODEL_POOL, unit["id"], _engine(unit["id"]))
    monkeypatch.setattr(utils, "convert_to_wav", _copy)
    monkeypatch.setattr(utils, "get_audio_duration", lambda *_: 7200.0)
    monkeypatch.setattr(model_manager.speech_check, "drop_unspoken_stock_phrases", lambda segments, _path: segments)
    monkeypatch.setattr(language_detection, "_step_create_montage", _copy)
    monkeypatch.setattr(language_detection, "_step_run_inference", lambda *_: {"detected_language": "de", "confidence": 0.9})

    async def _receive(name):
        while name not in state.left:
            await asyncio.sleep(0.01)
        return {"type": "http.disconnect"}

    monkeypatch.setattr(Request, "receive", property(lambda self: lambda: _receive(self.query_params.get("who"))))
    app = FastAPI()
    for module in (asr, detect, system):
        app.include_router(module.router)
    state.client = TestClient(app)

    def _send(who, route="/detect-language", **params):
        def _post():
            files = None if "local_path" in params else {"audio_file": (f"{who}.wav", io.BytesIO(sound.read_bytes()))}
            return state.client.post(route, params={"who": who, **params}, files=files)

        return pool.submit(_post)

    state.send = _send
    with ThreadPoolExecutor() as pool:
        yield state
        state.decode.set()
        monkeypatch.delenv(failing_separator.SETTING)
        for worker in multiprocessing.active_children():
            worker.kill()  # after a failed test one still waits
        isolated.shutdown_all()


def _in_separation(server, unit=FIRST):
    """Wait until the unit's worker is in a separation. Gives the file that keeps it there."""

    def _files():
        workers = [str(worker.pid) for worker in multiprocessing.active_children() if worker.name == WORKERS[unit]]
        return [file for file in server.waiting.iterdir() if file.name in workers]

    assert poll_until(_files, 30)
    return _files()[0]


def _go_on(server, unit=FIRST):
    _in_separation(server, unit).unlink()


def _waits(who):
    """The question is in line for a unit."""
    assert poll_until(lambda: _row(who).get("stage") == "Waiting for Hardware", 20), _row(who)


def _row(who):
    with scheduler.STATE.task_registry_lock:
        return next((dict(task) for task in scheduler.STATE.task_registry.values() if task.get("filename") == f"{who}.wav"), {})


def _start_over(server):
    """A film in its second isolation, after one question. Gives the film's future answer."""
    film = server.send("film", "/asr", **FILM)
    _in_separation(server)
    question = server.send("first question")
    assert poll_until(scheduler.STATE.unit_sync[FIRST]["pause_requested"].is_set, 20)
    _go_on(server)
    assert poll_until(lambda: len(server.ran) > 1 and server.ran[-1][0] == "question", 20)
    _go_on(server)
    assert question.result(20).json()["detected_language"] == "de"
    assert poll_until(lambda: server.ran[-1][0] == "film", 20)
    _in_separation(server)
    return film


def _ran(server, unit=FIRST):
    return [what for what, unit_id in server.ran if unit_id == unit]


def _assert_subtitle(film):
    answer = film.result(20)
    assert (answer.status_code, "Hello there" in answer.text) == (200, True)


def test_the_second_question_waits_and_then_goes_before_the_lines(server, caplog):
    """The dashboard and a client that watches /status still see the film at work. The log says once what the questions wait for."""
    caplog.set_level(logging.INFO, resumable_decode.logger.name)
    film = _start_over(server)
    questions = [server.send(f"question {number}") for number in (2, 3)]
    _waits("question 2")
    (row,) = [task for task in server.client.get("/status").json()["tasks"] if task["filename"] == "film.wav"]
    assert (row["status"], row["video_duration"], "Vocal Separation" in row["stage"]) == ("active", 7200.0, True)
    for _separation in ("film", "question", "question"):
        _go_on(server)
        assert poll_until(lambda: not any(server.waiting.iterdir()), 20)
    assert [question.result(20).status_code for question in questions] == [200, 200]
    _assert_subtitle(film)
    assert _ran(server) == ["film", "question", "film", "question", "question", "lines"]
    (told,) = [record.getMessage() for record in caplog.records if "won't be interrupted again" in record.getMessage()]
    assert FIRST in told and "film.wav" not in told


def test_a_film_that_nobody_interrupts_says_nothing(server, caplog):
    """One separation, as ever."""
    caplog.set_level(logging.INFO, resumable_decode.logger.name)
    film = server.send("film", "/asr", **FILM)
    _go_on(server)
    _assert_subtitle(film)
    assert _ran(server) == ["film", "lines"]
    assert "[UVR]" not in caplog.text


def test_the_worker_dies_in_the_second_isolation(server):
    """The new worker's try belongs to the same start, so the question goes on waiting."""
    film = _start_over(server)
    question = server.send("question")
    _waits("question")
    dead = _in_separation(server)
    os.kill(int(dead.name), signal.SIGKILL)
    dead.unlink()
    assert poll_until(lambda: _ran(server) == ["film", "question", "film", "film"], 20)
    _go_on(server)
    assert poll_until(lambda: _ran(server)[-1] == "question", 20)
    _go_on(server)
    assert question.result(20).status_code == 200
    _assert_subtitle(film)
    assert _ran(server) == ["film", "question", "film", "film", "question", "lines"]


def test_a_second_separation_of_the_same_job_doesnt_start_over_either(server, monkeypatch):
    """When the isolation of the music stretches fails, the whole film follows in a call of its own."""

    def _twice(audio_path, unit_id, isolate, _check):
        isolate(audio_path, unit_id, True)
        return isolate(audio_path, unit_id, True)

    monkeypatch.setattr(model_manager, "isolate_vocals", _twice)
    film = _start_over(server)
    _go_on(server)
    assert poll_until(lambda: len(server.ran) == 4, 20)
    question = server.send("question")
    _waits("question")
    for _separation in ("film", "question"):
        _go_on(server)
        assert poll_until(lambda: not any(server.waiting.iterdir()), 20)
    assert question.result(20).status_code == 200
    _assert_subtitle(film)
    assert _ran(server) == ["film", "question", "film", "film", "question", "lines"]


def test_a_film_whose_client_leaves_gives_the_unit_to_the_question(server):
    """After the piece it's on, as in the first isolation."""
    film = _start_over(server)
    question = server.send("question")
    _waits("question")
    server.left.add("film")
    _go_on(server)
    assert film.result(20).status_code == 499
    _go_on(server)
    assert question.result(20).status_code == 200
    assert _ran(server) == ["film", "question", "film", "question"]


def test_a_question_whose_client_leaves_stops_waiting(server):
    """The film would have paused after its isolation for nobody."""
    film = _start_over(server)
    question = server.send("question")
    _waits("question")
    server.left.add("question")
    assert question.result(5).status_code == 499
    assert not scheduler.STATE.unit_sync[FIRST]["pause_requested"].is_set()
    assert [task["status"] for task in server.history] == ["completed", "cancelled"]
    _go_on(server)
    _assert_subtitle(film)
    assert _ran(server) == ["film", "question", "film", "lines"]


def test_a_question_whose_client_leaves_before_the_film_has_paused(server):
    """The transcript's next check can be minutes away. The question ends as cancelled, not as failed, and the film isn't paused for it."""
    server.decode.clear()
    film = server.send("film", "/asr", language="en", clean_audio="false")
    assert poll_until(lambda: _ran(server) == ["lines"], 20)
    question = server.send("question")
    assert poll_until(scheduler.STATE.unit_sync[FIRST]["pause_requested"].is_set, 20)
    server.left.add("question")
    assert question.result(5).status_code == 499
    assert [task["status"] for task in server.history] == ["cancelled"]
    assert not scheduler.STATE.unit_sync[FIRST]["pause_requested"].is_set()
    server.decode.set()
    _assert_subtitle(film)


def test_a_question_that_may_have_others_behind_it_goes_on(server):
    """Questions about the same path share one answer, so the first client's leaving doesn't end it."""
    film = _start_over(server)
    question = server.send("sound", local_path=str(server.sound))
    _waits("sound")
    server.left.add("sound")
    for _separation in ("film", "question"):
        _go_on(server)
        assert poll_until(lambda: not any(server.waiting.iterdir()), 20)
    assert question.result(20).status_code == 200
    _assert_subtitle(film)


@pytest.mark.parametrize("server", [[FIRST, SECOND]], indirect=True)
@pytest.mark.parametrize("other_film", ["is done", "pauses for it"])
def test_a_question_takes_the_other_unit(server, other_film):
    """It isolates its own piece of sound there, in that unit's worker. The film isolates on the first one and isn't asked to pause."""
    server.decode.clear()
    film = server.send("film", "/asr", **FILM)
    _in_separation(server)
    other = server.send("other", "/asr", language="en", clean_audio="false")
    assert poll_until(lambda: ("lines", SECOND) in server.ran, 20)
    first = server.send("first question")
    assert poll_until(scheduler.STATE.unit_sync[FIRST]["pause_requested"].is_set, 20)
    for _separation in ("film", "question"):
        _go_on(server)
        assert poll_until(lambda: not any(server.waiting.iterdir()), 20)
    assert first.result(20).status_code == 200
    films = _in_separation(server)
    if other_film == "is done":
        server.decode.set()
        _assert_subtitle(other)
    question = server.send("question")
    if other_film == "pauses for it":
        assert poll_until(scheduler.STATE.unit_sync[SECOND]["pause_requested"].is_set, 20)
        server.decode.set()
    _go_on(server, SECOND)
    assert not scheduler.STATE.unit_sync[FIRST]["pause_requested"].is_set()
    assert question.result(20).status_code == 200
    _assert_subtitle(other)
    assert films.exists() and not film.done()
    _go_on(server)
    _assert_subtitle(film)
    went_on = ["lines"] if other_film == "pauses for it" else []
    assert (_ran(server), _ran(server, SECOND)) == (["film", "question", "film", "lines"], ["lines", "question", *went_on])
