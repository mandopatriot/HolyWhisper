"""A client that disconnects stops its /asr job. The test client can't disconnect, so the request says it did."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi import Request

from modules.inference import scheduler
from modules.inference.runtime import model_manager
from tests.integration.concurrency.concurrency_fixtures import create_test_wav_file
from tests.polling_helpers import poll_until


@pytest.fixture(name="served")
def _served(client, monkeypatch, tmp_path, tmp_path_factory):
    """The CPU unit's engine gives a segment per ``step``. ``ask(name)`` sends a request, ``left`` holds who has gone."""
    state = SimpleNamespace(left=set(), given=[], history=[], step=threading.Semaphore(0), temp=tmp_path_factory.mktemp("temp"))
    wav = create_test_wav_file(str(tmp_path / "a.wav"), duration_sec=5)

    def _segments():
        for index in range(5):
            state.given.append(index)
            assert state.step.acquire(timeout=10)
            yield SimpleNamespace(start=float(index), end=index + 1.0, text=f"line {index}", words=None)

    async def _disconnect(name):
        while name not in state.left:
            await asyncio.sleep(0.01)
        return {"type": "http.disconnect"}

    info = SimpleNamespace(language="en", language_probability=1.0, duration=5.0)
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [{"type": "CPU", "id": "CPU", "name": "Host CPU"}])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())  # one unit, whatever an earlier test left
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr("modules.core.config.TEMP_DIR", str(state.temp))
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", state.history.append)
    monkeypatch.setattr(model_manager, "_build_engine", lambda *_: SimpleNamespace(transcribe=lambda *_a, **_k: (_segments(), info)))
    monkeypatch.setattr(Request, "receive", property(lambda self: lambda: _disconnect(self.query_params["who"])))
    with ThreadPoolExecutor() as pool:
        state.ask = lambda who: pool.submit(client.post, f"/asr?language=en&who={who}&local_path={wav}")
        yield state


def test_leaving_stops_the_queued_job_and_then_the_running_one(served, monkeypatch):
    """The queued one never takes the unit; the running one ends after its segment and gives back the unit and its files."""
    stem = served.temp / "stem.wav"  # as from an isolated worker: no request tracks it
    monkeypatch.setattr(model_manager, "_isolate_vocals_if_needed", lambda *_: stem.write_bytes(b"stem") and str(stem))
    running = served.ask("running")
    assert poll_until(lambda: served.given)
    queued = served.ask("queued")
    assert poll_until(lambda: scheduler.STATE.queued_sessions == 1)
    served.left.add("queued")
    assert (queued.result(10).status_code, scheduler.STATE.queued_sessions) == (499, 0)
    served.left.add("running")
    time.sleep(0.1)
    served.step.release(5)
    assert (running.result(10).status_code, served.given, list(served.temp.iterdir())) == (499, [0], [])
    assert ([task["status"] for task in served.history], scheduler.STATE.hw_pool.qsize()) == (["cancelled", "cancelled"], 1)


def test_a_transcript_already_made_is_kept(served, monkeypatch):
    """Leaving after the last segment still leaves a completed task in the history."""
    done, finish = "modules.inference.pipeline.post_processing.post_process_results", model_manager.post_processing.post_process_results
    monkeypatch.setattr(done, lambda result: served.left.add("late") or time.sleep(0.1) or finish(result))
    served.step.release(5)
    assert (served.ask("late").result(10).status_code, served.history[0]["status"]) == (200, "completed")
