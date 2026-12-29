"""A separation whose worker process is killed, as Linux does when memory runs out, costs the request its isolation and not its subtitle."""

from __future__ import annotations

import asyncio
import io
import multiprocessing
import os
import signal
import sys
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from modules.api.routes import asr
from modules.core import config, utils
from modules.inference import scheduler, stopping
from modules.inference.engines import worker_channel
from modules.inference.pipeline import preprocessing, preprocessing_worker
from modules.inference.pipeline.preprocessing import helpers, isolated, stems
from modules.inference.runtime import model_manager, resumable_decode
from tests.inference.pipeline import failing_separator
from tests.polling_helpers import poll_until

CPU = {"id": "CPU", "type": "CPU", "name": "Host CPU"}


def _workers():
    return [process.pid for process in multiprocessing.active_children() if process.name.startswith("uvr-")]


@pytest.fixture(name="separator", params=["", "1"], ids=["one thread", "next window ahead"])
def fixture_separator(request, monkeypatch, tmp_path):
    """The CPU unit's separator in a real worker process, which waits in the ``step`` that ``on_wait`` names.

    ``on_wait(step, *actions)`` calls each action with the process id of the next worker that waits there. A worker that starts
    after the last action's turn doesn't wait.
    """
    monkeypatch.setenv(failing_separator.AHEAD, request.param)
    failing_separator.install(monkeypatch.setattr, lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    monkeypatch.setattr(preprocessing_worker, "worker_main", failing_separator.worker_main)
    monkeypatch.setattr(preprocessing.config, "ISOLATE_PREPROCESSING", True)
    waiting = tmp_path / "waiting"
    waiting.mkdir()
    monkeypatch.setenv(failing_separator.WAITING, str(waiting))
    monkeypatch.setattr(config, "AGGRESSIVE_OFFLOAD", True)
    manager = preprocessing.create_manager(CPU)

    def _act(actions):
        for turn, action in enumerate(actions, start=1):
            assert poll_until(lambda: any(waiting.iterdir()), 60)
            (file,) = waiting.iterdir()
            if turn == len(actions):
                monkeypatch.delenv(failing_separator.SETTING)
            action(int(file.name))
            file.unlink()

    def _on_wait(step, *actions):
        monkeypatch.setenv(failing_separator.SETTING, f"waits {step} any")
        threading.Thread(target=_act, args=(actions,)).start()

    yield SimpleNamespace(manager=manager, on_wait=_on_wait)
    isolated.shutdown_all()


def _kill(pid):
    os.kill(pid, signal.SIGKILL)


@pytest.fixture(name="ask")
def fixture_ask(separator, monkeypatch, tmp_path):
    """``ask.request()`` gives the status, whether the text came, and what was decoded: the file, and how many separation workers
    ran meanwhile. ``ask.history`` has the finished jobs, the newest first."""
    mix = tmp_path / "mix.wav"
    mix.write_bytes(b"RIFF")
    info = SimpleNamespace(language="en", language_probability=0.9, duration=40.0)
    decoded, history = [], []

    def _transcribe(path, **_kwargs):
        decoded.append((os.path.basename(path), len(_workers())))
        return [SimpleNamespace(start=0.0, end=1.0, text=" Hello there", words=None)], info

    engine = mock.Mock(engine_type="INTEL-WHISPER", model_id="m")
    engine.transcribe.side_effect = _transcribe
    model_manager.PREPROCESSOR_POOL["CPU"] = separator.manager
    model_manager.MODEL_POOL["CPU"] = engine
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", lambda task: history.insert(0, dict(task)))
    monkeypatch.setattr(utils, "convert_to_wav", lambda *_args, **_kwargs: str(mix))
    monkeypatch.setattr(model_manager.speech_check, "drop_unspoken_stock_phrases", lambda segments, _path: segments)
    app = FastAPI()
    app.include_router(asr.router)

    def _ask():
        upload = {"audio_file": ("film.wav", io.BytesIO(b"RIFF" + b"\x00" * 40))}
        answer = TestClient(app).post("/asr", params={"language": "en", "clean_audio": "true"}, files=upload)
        return answer.status_code, "Hello there" in answer.text, decoded.pop() if decoded else None

    return SimpleNamespace(request=_ask, history=history)


def _job(ask):
    return ask.history[0]["status"], ask.history[0].get("isolation")


@pytest.mark.parametrize("step", ["load", "separation"])
def test_the_client_gets_the_subtitle_of_the_original_sound(separator, ask, step):
    """After the second worker too. During the decode no third one runs, and the next request is isolated again."""
    separator.on_wait(step, _kill, _kill)
    assert ask.request() == (200, True, ("mix.wav", 0))
    assert _job(ask) == ("completed", "skipped")
    reason = ask.history[0]["isolation_skip_reason"]
    assert reason.startswith("separation failed twice: UVR CPU worker died during 'separate' (killed by signal 9 (SIGKILL")
    assert ask.request() == (200, True, ("stem_(Vocals).wav", 1))
    assert _job(ask) == ("completed", None)


def test_one_killed_worker_costs_nothing(separator, ask):
    """Whatever killed it, a new one separates the file."""
    separator.on_wait("separation", _kill)
    assert ask.request() == (200, True, ("stem_(Vocals).wav", 1))
    assert _job(ask) == ("completed", None)


@pytest.mark.usefixtures("separator")
def test_workers_that_end_by_themselves_count_the_same(ask, monkeypatch):
    """A library can end the process as well."""
    monkeypatch.setenv(failing_separator.SETTING, "exit separation any")
    assert ask.request() == (200, True, ("mix.wav", 0))
    assert "exit code 3" in ask.history[0]["isolation_skip_reason"]


@pytest.mark.parametrize(
    ("starts", "decoded", "reason"), [(1, "stem_(Vocals).wav", ""), (2, "mix.wav", "separation failed twice: [Errno 11]")]
)
def test_a_worker_that_cannot_start_counts_the_same(separator, ask, starts, decoded, reason):
    """The machine has no memory or no process left for it, at the first start or also at the second."""
    channel = vars(separator.manager)["_channel"]
    refused, start = [], vars(worker_channel.WorkerChannel)["_ensure_worker"]

    def _refused_at_first(self):
        if self is channel and len(refused) < starts:
            refused.append(True)
            raise BlockingIOError(11, "Resource temporarily unavailable")
        start(self)

    with mock.patch.object(worker_channel.WorkerChannel, "_ensure_worker", _refused_at_first):
        status, subtitle, found = ask.request()
    assert (status, subtitle, found[0]) == (200, True, decoded)
    assert _job(ask) == ("completed", "skipped" if reason else None)
    assert (ask.history[0].get("isolation_skip_reason") or "").startswith(reason)


@pytest.fixture(name="leave")
def fixture_leave(monkeypatch):
    """Let the client disconnect. The test client can't, so the request says it did."""
    left, noticed = threading.Event(), threading.Event()

    async def _disconnect():
        while not left.is_set():
            await asyncio.sleep(0.01)
        noticed.set()
        return {"type": "http.disconnect"}

    monkeypatch.setattr(Request, "receive", property(lambda _request: _disconnect))
    return lambda: left.set() or noticed.wait(5)


@pytest.mark.parametrize("ending", ["client left", "server stops"])
def test_a_job_that_ends_with_its_worker_is_cancelled(separator, ask, leave, monkeypatch, ending):
    """No subtitle for nobody, and no failed isolation in the history."""
    monkeypatch.setattr(stopping, "REQUESTED", threading.Event())
    end, status = {"client left": (leave, 499), "server stops": (stopping.REQUESTED.set, 503)}[ending]
    separator.on_wait("separation", _kill, lambda pid: os.kill(pid, signal.SIGSTOP) or [end(), _kill(pid)])
    assert ask.request() == (status, False, None)
    assert _job(ask) == ("cancelled", None)


def test_a_pause_is_not_a_killed_worker(separator, monkeypatch, tmp_path):
    """The separation is given up for the other job and begins again after it, on the same worker."""
    film, pending, paused = tmp_path / "film.wav", threading.Event(), []
    film.write_bytes(b"RIFF")
    monkeypatch.setattr(resumable_decode, "preemption_pending", pending.is_set)

    def _pause(pid):
        paused.append(pid)
        pending.set()
        assert poll_until(lambda: not pending.is_set())

    separator.on_wait("separation", _pause, paused.append)
    waits = mock.Mock(side_effect=lambda: paused.append("wait") or pending.clear())
    stem = resumable_decode.separate(separator.manager, str(film), force=True, stage="Vocal Separation", preemption_check=waits)
    (worker,) = _workers()
    assert (os.path.basename(stem), paused, stems.take_isolation_skip()) == ("stem_(Vocals).wav", [worker, "wait", worker], None)


@pytest.mark.parametrize("kills", [0, 1, 2])
def test_no_copy_of_the_film_stays_behind(separator, monkeypatch, tmp_path, kills):
    """The first worker's is gone before the second one starts, which has its own, and nothing is left in the end."""
    film, temp, copies = tmp_path / "film.wav", tmp_path / "temp", []
    film.write_bytes(b"RIFF")
    temp.mkdir()
    monkeypatch.setenv("WHISPER_TEMP_DIR", str(temp))
    told, apply = threading.Semaphore(0), isolated.apply_worker_progress

    def _apply(event):
        apply(event)
        if event.get("files"):
            told.release()

    monkeypatch.setattr(isolated, "apply_worker_progress", _apply)

    def _kill_once_the_server_knows(pid):
        assert told.acquire(timeout=60)
        copies.append(len(list(temp.glob("*.wav"))))
        _kill(pid)

    if kills:
        separator.on_wait("separation", *[_kill_once_the_server_knows] * kills)
    path = separator.manager.preprocess_audio(str(film), force=True)
    assert path == str(film) if kills == 2 else os.path.basename(path) == "stem_(Vocals).wav" and os.path.exists(path)
    assert (copies, list(temp.glob("*.wav"))) == ([1] * kills, [])


@pytest.fixture(name="hang")
def fixture_hang(separator, monkeypatch, tmp_path):
    """The next separation hangs until its worker is ended, after 1.5 s. ``hang.temp`` is the folder with the films' copies."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setenv("WHISPER_TEMP_DIR", str(temp))
    monkeypatch.setenv(failing_separator.GIVE_UP_AFTER, "0.5")
    monkeypatch.setattr(isolated, "_CALL_TIMEOUT_SEC", 1.5)
    monkeypatch.setattr(worker_channel, "_ABANDON_DRAIN_TIMEOUT_SEC", 5.0)
    film, ended = tmp_path / "film.wav", threading.Event()
    film.write_bytes(b"RIFF")
    separator.on_wait("separation", lambda pid: poll_until(lambda: pid not in _workers(), 60) and ended.set())
    yield SimpleNamespace(film=str(film), copies=lambda: len(list(temp.glob("*.wav"))))
    assert ended.wait(60)


def test_a_hanging_separation_leaves_no_copy_of_the_film(separator, hang):
    """The server ends that worker itself, and there's no second try that could clean up."""
    with pytest.raises(worker_channel.WorkerTimeoutError):
        separator.manager.preprocess_audio(hang.film, force=True)
    assert hang.copies() == 0


def test_nor_does_one_whose_client_left(separator, hang):
    """Its worker lives on with the thread that hangs, until the next film needs it. That one is isolated by a new worker."""

    def _leave():
        if hang.copies():
            raise stopping.JobAbandoned

    with pytest.raises(stopping.JobAbandoned):
        separator.manager.preprocess_audio(hang.film, force=True, yield_cb=_leave)
    (worker,) = _workers()
    assert hang.copies() == 0  # the server removes it as soon as nobody waits for this film
    path = separator.manager.preprocess_audio(hang.film, force=True)
    assert (os.path.basename(path), hang.copies(), worker in _workers()) == ("stem_(Vocals).wav", 0, False)


def test_the_film_itself_is_never_removed(tmp_path):
    """Whatever a killed worker told of: the second one and the decode still need the input."""
    film, copy = tmp_path / "film.wav", tmp_path / "copy.wav"
    film.write_bytes(b"RIFF")
    copy.write_bytes(b"RIFF")

    def _killed():
        yield {"event": "progress", "files": [str(film), str(copy)]}
        raise worker_channel.WorkerError("killed")

    with pytest.raises(worker_channel.WorkerError):
        list(vars(isolated)["_without_leftovers"](_killed(), str(film)))
    assert (film.exists(), copy.exists()) == (True, False)


def _half_voices(folder, monkeypatch, *names):
    """These files in the one output folder, as audio-separator's atomic_output_path names them."""
    monkeypatch.setattr(helpers, "candidate_output_dirs", lambda: [str(folder / "gone"), str(folder)])
    files = [folder / name for name in names]
    for file in files:
        file.write_bytes(b"half")
    return files


def test_the_half_written_voice_goes_with_the_killed_worker(tmp_path, monkeypatch):
    """Up to 1.3 GB, in memory with our compose. Another job's and a finished voice stay."""
    copy, film = tmp_path / "tmpa__bcd_.wav", tmp_path / "tmpready.uvr-full-band.wav"
    half, own, other, whole = _half_voices(
        tmp_path,
        monkeypatch,
        ".tmpa_bcd_(Vocals)_model.wav.x1y2.wav",
        ".tmpready.uvr-full-band_(Vocals).wav.x3.wav",
        ".tmpother_(Vocals)_model.wav.x4.wav",
        "tmpa_bcd_(Vocals)_model.wav",
    )

    def _killed():
        yield {"event": "progress", "files": [str(copy)]}
        raise worker_channel.WorkerError("killed")

    with pytest.raises(worker_channel.WorkerError):
        list(vars(isolated)["_without_leftovers"](_killed(), str(film)))
    assert [file.exists() for file in (half, own, other, whole)] == [False, False, True, True]


def test_a_pause_leaves_the_half_written_voice(tmp_path, monkeypatch):
    """The worker is alive and may still be writing it. It removes the file itself."""
    (half,) = _half_voices(tmp_path, monkeypatch, ".tmpcopy_(Vocals)_model.wav.x1.wav")
    told = (event for event in [{"event": "progress", "files": [str(tmp_path / "tmpcopy.wav")]}, {"event": "tick"}])
    events = vars(isolated)["_without_leftovers"](told, str(tmp_path / "film.wav"))
    next(events)
    events.close()
    assert half.exists()


@pytest.mark.parametrize("read", [1, 2])
def test_a_voice_that_nobody_takes_is_removed(tmp_path, read):
    """A pause can end the stream after the worker has handed its voice over, and before the server has read that."""
    film, voice = tmp_path / "film.wav", tmp_path / "voice.wav"
    film.write_bytes(b"RIFF")
    voice.write_bytes(b"RIFF")
    worker = ({"event": "progress", "files": [str(voice)]}, {"event": "result", "path": str(voice)})
    events = vars(isolated)["_without_leftovers"]((event for event in worker), str(film))
    for _event in range(read):
        next(events)
    events.close()
    assert (film.exists(), voice.exists()) == (True, read == 2)


def test_a_job_of_another_unit_goes_on_after_the_worker_was_killed(separator, monkeypatch, tmp_path):
    """Units of one kind share a worker. This job's separator was in the one that another job lost before this one's turn."""
    film, load = tmp_path / "film.wav", vars(isolated.IsolatedPreprocessor)["_ensure_loaded"]
    film.write_bytes(b"RIFF")

    def _loads_and_waits(manager):
        handle = load(manager)
        for worker in _workers():
            _kill(worker)
        assert poll_until(lambda: not _workers())
        return handle

    monkeypatch.setattr(isolated.IsolatedPreprocessor, "_ensure_loaded", _loads_and_waits)
    assert os.path.basename(separator.manager.preprocess_audio(str(film), force=True)) == "stem_(Vocals).wav"


def test_an_error_from_the_second_worker_is_still_raised(separator, monkeypatch):
    """The worker is alive and says what's wrong, so this is no killed one."""
    errors = iter([worker_channel.WorkerError("killed"), worker_channel.WorkerReportedError("KeyError: 'x'")])
    monkeypatch.setattr(separator.manager, "_separate_once", mock.Mock(side_effect=errors))
    with pytest.raises(worker_channel.WorkerReportedError):
        separator.manager.preprocess_audio("film.wav", force=True)
