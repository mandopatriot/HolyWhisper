"""A stopping server drops its jobs. A real uvicorn on a free port, stopped the way its signal handler does it."""

import asyncio
import concurrent.futures
import http.client
import json
import logging
import socket
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi import FastAPI, Request

from modules.api.routes import detect_coalescing
from modules.api.support import audio_standardization, clean_stop
from modules.inference import scheduler, stopping
from modules.inference.runtime import model_manager
from modules.inference.scheduler import abandoned
from tests.integration.concurrency.concurrency_fixtures import create_test_wav_file
from tests.polling_helpers import poll_until


@pytest.fixture(autouse=True)
def _fresh_scheduler(monkeypatch):
    """One unit and no jobs, whatever an earlier test left."""
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [{"type": "CPU", "id": "CPU", "name": "Host CPU"}])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True


@pytest.fixture(name="stop_sec")
def _stop_sec():
    """How long the jobs get. A test overrides it."""
    return 7.0


@pytest.fixture(name="serving")
def _serving(monkeypatch, stop_sec):
    """Serves one /job that runs ``serving.job`` in a worker thread, as /asr does. ``stop()`` is the signal."""
    app, state, servers = FastAPI(), SimpleNamespace(job=None, error=None, exited=threading.Event()), []

    @app.get("/job")
    async def _job(request: Request):
        *_, state.error = await abandoned.run(request, state.job)

    def _start(server, sockets):
        servers.append(server)
        uvicorn.Server.run(server, sockets)

    monkeypatch.setattr(uvicorn.Server, "install_signal_handlers", lambda _self: None, raising=False)
    monkeypatch.setattr("modules.api.support.clean_stop._Server.run", _start)
    monkeypatch.setattr("modules.api.support.clean_stop.os._exit", lambda code: state.exited.set())
    monkeypatch.setattr("modules.api.support.clean_stop._STOP_SEC", stop_sec)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        state.port = free.getsockname()[1]
    thread = threading.Thread(target=clean_stop.serve, args=(app, "127.0.0.1", state.port), daemon=True)
    thread.start()
    assert poll_until(lambda: servers and servers[0].started)

    def _stop():
        servers[0].should_exit = True
        thread.join(10)
        return not thread.is_alive()

    state.stop = _stop
    yield state
    _stop()
    servers[0].deadline.cancel()  # it would end the test run
    stopping.REQUESTED.clear()


def _ask(port, answers):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        client.request("GET", "/job")
        answers.append(client.getresponse().status)
    except ConnectionError as lost:
        answers.append(type(lost).__name__)


def test_a_stop_drops_the_running_job_and_closes_its_connection(serving, caplog):
    """No answer for the client: Bazarr would read one as the subtitle, and sends the job again after a lost connection."""
    running, answers = threading.Event(), []

    def _job():
        running.set()
        while True:
            abandoned.check()
            time.sleep(0.01)

    serving.job = _job
    client = threading.Thread(target=_ask, args=(serving.port, answers))
    client.start()
    assert running.wait(5)
    with caplog.at_level(logging.INFO):
        assert serving.stop()
    client.join(5)
    assert answers == ["RemoteDisconnected"]
    assert serving.error == ("Cancelled: the server stopped before the job finished", 503)
    assert "[Stop] Stopping. Jobs dropped: none" in caplog.text  # this job isn't in the scheduler's list
    assert not serving.exited.is_set()


@pytest.mark.parametrize("stop_sec", [0.2])
def test_a_job_that_cannot_be_interrupted_does_not_hold_the_stop(serving, monkeypatch, caplog, tmp_path):
    """Docker kills after 10 seconds, so the process ends itself before that. The job is in the log and the history, its files are gone."""
    history, task_id = [], str(uuid.uuid4())
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", history.append)
    monkeypatch.setattr("modules.core.config.PERSISTENT_DIR", str(tmp_path))
    folder = tmp_path / "tmp" / f"job_{task_id}"
    folder.mkdir(parents=True)
    (folder / "chunk_0.wav").write_bytes(b"audio")
    scheduler.STATE.task_registry[task_id] = {"task_id": task_id, "filename": "film.mkv", "stage": "Loading"}
    running = threading.Event()
    serving.job = lambda: running.set() or serving.exited.wait(5) and (None, None, None)
    threading.Thread(target=_ask, args=(serving.port, [])).start()
    assert running.wait(5)
    assert serving.stop()
    assert serving.exited.is_set()
    assert "Jobs dropped: film.mkv (Loading)" in caplog.text
    assert "ending anyway: film.mkv (Loading)" in caplog.text
    assert [(task["filename"], task["status"], task["result"]["status_code"]) for task in history] == [("film.mkv", "cancelled", 503)]
    assert not folder.exists()


def test_a_job_that_goes_on_cannot_change_its_status_before_it_is_saved(monkeypatch):
    """Its next progress update made the job a completed one in the history."""
    history, updates = [], []
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", history.append)
    monkeypatch.setattr("modules.api.support.clean_stop.os._exit", lambda code: None)
    task = scheduler.STATE.task_registry["busy"] = {"task_id": "busy", "filename": "film.mkv"}
    save = scheduler.finalize_stale_task

    def _progress():
        with scheduler.STATE.task_registry_lock:
            task["status"] = "post-processing"

    def _save(task_id):
        updates.append(threading.Thread(target=_progress))
        updates[0].start()
        updates[0].join(0.2)
        save(task_id)

    monkeypatch.setattr(scheduler, "finalize_stale_task", _save)
    clean_stop._end_now()
    updates[0].join(5)
    assert [entry["status"] for entry in history] == ["cancelled"]


def test_a_start_that_fails_does_not_say_that_the_server_runs(caplog):
    """The server logs that line itself when its port is open already."""

    async def _app(_scope, receive, send):
        await receive()
        await send({"type": "lifespan.startup.failed", "message": "no model folder"})

    with socket.create_server(("127.0.0.1", 0)) as port, caplog.at_level(logging.INFO), pytest.raises(SystemExit) as ended:
        clean_stop.serve(_app, "127.0.0.1", 1, [port])
    assert ended.value.code == 3
    assert "no model folder" in caplog.text and "running on" not in caplog.text


def test_a_server_that_never_started_exits_with_uvicorns_code(monkeypatch):
    """serve stands in for uvicorn.run, whose exit code says that the port was taken."""
    monkeypatch.setattr("modules.api.support.clean_stop._Server.run", lambda _self, _sockets: None)
    with pytest.raises(SystemExit) as ended:
        clean_stop.serve(FastAPI(), "127.0.0.1", 1)
    assert ended.value.code == 3


@pytest.fixture(name="stopping_now")
def _stopping_now():
    stopping.REQUESTED.set()
    yield
    stopping.REQUESTED.clear()


@pytest.mark.usefixtures("stopping_now")
def test_the_first_conversion_stops_too(tmp_path):
    """A film's first FFmpeg run is the longest step without a check of its own."""
    with pytest.raises(stopping.JobAbandoned):
        audio_standardization.get_clean_wav_or_error(create_test_wav_file(str(tmp_path / "a.wav"), duration_sec=1))


@pytest.mark.usefixtures("stopping_now")
def test_a_language_detection_is_dropped_as_well(client, tmp_path):
    """It has no client to lose, as others may share its answer, but nobody is left to read this one."""
    wav = create_test_wav_file(str(tmp_path / "a.wav"), duration_sec=1)
    answer = client.post(f"/detect-language?local_path={wav}")
    assert (answer.status_code, json.loads(answer.data)["error"]) == (503, "Cancelled: the server stopped before the job finished")


@pytest.mark.usefixtures("stopping_now")
def test_a_detection_that_waits_for_the_same_answer_is_cancelled_too(monkeypatch):
    """It gets the first request's 503, which made it a failed one in the history."""
    history, shared = [], concurrent.futures.Future()
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", history.append)
    shared.set_result((None, abandoned.error()))
    context = {"request_json": {}, "caller_info": {}, "endpoint": "/detect-language"}
    asyncio.run(detect_coalescing._await_shared_result_with_dashboard_task(shared, "film", "film.mkv", worker_context=context))
    assert [(task["status"], task["result"]["status_code"]) for task in history] == [("cancelled", 503)]


def test_a_stop_leaves_the_loaded_models_alone(monkeypatch):
    """The last job's end or the idle timer may unload them just then, and a worker's unload gives up during a stop."""
    pool = {"CPU": SimpleNamespace(unload=stopping.check)}
    monkeypatch.setattr(model_manager, "MODEL_POOL", pool)
    monkeypatch.setattr(stopping, "REQUESTED", threading.Event())
    stopping.REQUESTED.set()
    model_manager.unload_models()
    assert list(pool) == ["CPU"]
