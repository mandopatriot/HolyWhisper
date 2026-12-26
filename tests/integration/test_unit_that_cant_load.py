"""Two units, and one of them can't load its engine: a card without free memory, or one whose driver is gone."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from modules.core import config, utils
from modules.inference import scheduler
from modules.inference.pipeline import preprocessing
from modules.inference.runtime import concurrency, model_manager, unit_rest
from tests.integration.concurrency.concurrency_fixtures import create_test_wav_file
from tests.polling_helpers import poll_until

_CARD = {"type": "CUDA", "id": "cuda:0", "name": "NVIDIA card"}
_INTEL = {"type": "GPU", "id": "GPU", "name": "Intel iGPU"}


@pytest.fixture(name="server")
def _server(client, monkeypatch, tmp_path):
    """The routes over both units. ``broken`` holds the units that can't load, ``loads`` and ``ran`` what happened."""
    server = SimpleNamespace(broken={"cuda:0"}, loads=[], ran=[], history=[])
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [_CARD, _INTEL])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", lambda task: server.history.append(dict(task)))
    monkeypatch.setattr(model_manager, "MODEL_POOL", {})
    monkeypatch.setattr(model_manager, "PREPROCESSOR_POOL", {})
    line = SimpleNamespace(start=0.0, end=1.0, text="a line", words=None)
    info = SimpleNamespace(language="en", language_probability=1.0, duration=2.0)
    audio = create_test_wav_file(str(tmp_path / "audio.wav"), duration_sec=2)

    def _build(_engine, _model, unit):
        server.loads.append(unit["id"])
        if unit["id"] in server.broken:
            raise RuntimeError("CUDA failed with error out of memory")

        def _transcribe(_path, **_call):
            server.ran.append(unit["id"])
            return iter([line]), info

        return SimpleNamespace(transcribe=_transcribe)

    def _detect(*_args, **_kwargs):
        server.ran.append("detection")
        return {"detected_language": "en", "language": "en", "language_code": "en", "confidence": 0.9, "all_probabilities": {"en": 0.9}}

    def _send(route="/asr?language=en"):
        with open(audio, "rb") as file:
            return client.post(route, files={"audio_file": ("audio.wav", file.read(), "audio/wav")})

    monkeypatch.setattr(model_manager, "_build_engine", _build)
    monkeypatch.setattr(model_manager, "run_language_detection_core", _detect)
    server.send = _send
    yield server
    unit_rest.end_all(scheduler.STATE)
    state = scheduler.STATE
    assert (
        state.hw_pool.qsize() == state.accel_limit == state.model_lock._value == len(config.HARDWARE_UNITS)
    )  # nothing got lost or doubled


def test_the_jobs_go_to_the_unit_that_works(server):
    """Every job got a 500 before, as the fastest unit was free again at once."""
    assert [server.send().status_code for _ in range(3)] == [200] * 3
    with ThreadPoolExecutor(8) as pool:
        assert {answer.status_code for answer in pool.map(lambda _: server.send(), range(8))} == {200}
    assert server.ran == ["GPU"] * 11
    assert server.loads == ["cuda:0", "GPU"]
    assert [(job["status"], job["unit_id"] or job["history_unit_id"], job.get("error")) for job in server.history] == [
        ("completed", "GPU", None)
    ] * 11


def test_no_vocal_isolation_is_set_up_for_a_unit_that_cant_load(server, monkeypatch):
    """With the driver gone that failed as well, before anybody looked at the engine, and the unit didn't rest."""
    made, create = [], preprocessing.create_manager

    def _create(unit):
        made.append(unit["id"])
        if unit["id"] in server.broken:
            raise RuntimeError("no CUDA driver")
        return create(unit)

    monkeypatch.setattr(preprocessing, "create_manager", _create)
    assert [server.send().status_code for _ in range(2)] == [200, 200]
    assert (server.ran, set(made)) == (["GPU", "GPU"], {"GPU"})


@pytest.mark.parametrize("error", [RuntimeError("CUDA failed with error out of memory"), OSError(12, "Cannot allocate memory")])
def test_a_unit_whose_worker_ended_and_cant_load_again_rests_too(server, monkeypatch, error):
    """The pool still had the engine of the worker that was gone, so each job went there and got a 500."""

    class _Isolated:
        """As far as the pool sees one: its worker can end, and then it loads the model again."""

        IS_ISOLATED_ENGINE, engine_type = True, "FASTER-WHISPER"

        def __init__(self, unit):
            self.unit = unit

        def load_again_if_ended(self):
            """The card's memory may be gone by then."""
            server.loads.append(self.unit["id"])
            if self.unit["id"] in server.broken:
                raise error

        def transcribe(self, _path, **_call):
            """One line, from a unit that works."""
            self.load_again_if_ended()
            server.ran.append(self.unit["id"])
            return iter([SimpleNamespace(start=0.0, end=1.0, text="a line", words=None)]), SimpleNamespace(
                language="en", language_probability=1.0, duration=2.0
            )

    monkeypatch.setattr(model_manager, "_build_engine", lambda _engine, _model, unit: _Isolated(unit))
    server.broken.clear()
    assert server.send().status_code == 200
    server.broken.add("cuda:0")
    assert [server.send().status_code for _ in range(3)] == [200] * 3
    assert server.ran == ["cuda:0"] + ["GPU"] * 3
    assert "cuda:0" not in model_manager.MODEL_POOL


def test_a_card_that_comes_back_is_used_again(server, monkeypatch):
    """It's tried again after a while. A job that finds it still broken goes on to the other one."""
    monkeypatch.setattr(unit_rest, "REST_SEC", 0.2)
    for _ in range(2):
        assert server.send().status_code == 200
        assert poll_until(lambda: scheduler.STATE.hw_pool.qsize() == 2, timeout=20)
    assert server.loads == ["cuda:0", "GPU", "cuda:0"]
    server.broken.clear()
    assert server.send().status_code == 200
    assert server.ran == ["GPU", "GPU", "cuda:0"]


def test_a_job_tries_the_unit_that_rests_before_it_fails(server):
    """The card works again while it rests, and then the other unit breaks. The job failed with the other one's error."""
    assert server.send().status_code == 200
    server.broken.clear()
    server.broken.add("GPU")
    model_manager.MODEL_POOL.clear()
    assert server.send().status_code == 200
    assert (server.loads, server.ran) == (["cuda:0", "GPU", "GPU", "cuda:0"], ["GPU", "cuda:0"])
    assert list(scheduler.STATE.resting_units) == ["GPU"]


def test_a_job_that_rests_every_unit_ends(server):
    """The card is still broken when the job comes back to it."""
    assert server.send().status_code == 200
    server.broken.add("GPU")
    model_manager.MODEL_POOL.clear()
    assert server.send().status_code == 500
    assert server.loads == ["cuda:0", "GPU", "GPU", "cuda:0"]


def test_with_no_unit_that_works_each_job_tries_them_all(server, caplog):
    """And says why it failed. The first one that works again takes the next job, without a wait."""
    server.broken.add("GPU")
    for _ in range(2):
        caplog.clear()
        assert server.send().status_code == 500
        assert "failed to load on Intel iGPU: RuntimeError: CUDA failed with error out of memory" in caplog.text
    assert server.loads == ["cuda:0", "GPU"] * 2
    server.broken.remove("cuda:0")
    assert server.send().status_code == 200
    assert server.ran == ["cuda:0"]


@pytest.mark.parametrize("priority", [False, True])
def test_with_three_broken_units_each_job_loads_once_on_each(server, monkeypatch, priority):
    """While other jobs brought units back, a job went round and round: up to 19 loads before its client got the error.
    None waits for a rest to end either, which is 5 minutes."""
    began = time.monotonic()
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [_CARD, _INTEL, {"type": "GPU", "id": "GPU.1", "name": "Intel card"}])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    loads = {}

    def _broken(_engine, _model, unit):
        loads.setdefault(threading.get_ident(), []).append(unit["id"])
        time.sleep(0.01 * len(unit["id"]))  # the units take different times to fail
        raise RuntimeError("CUDA failed with error out of memory")

    def _job(_number):
        utils.THREAD_CONTEXT.reset()
        utils.THREAD_CONTEXT.is_priority = priority
        with pytest.raises(unit_rest.EngineNotLoadedError), scheduler.early_task_registration(filename="film.mkv"):
            with concurrency.model_lock_ctx(priority=priority):
                pass
        return loads.pop(threading.get_ident())

    monkeypatch.setattr(model_manager, "_build_engine", _broken)
    with ThreadPoolExecutor(6) as pool:
        each = list(pool.map(_job, range(12)))
    assert [sorted(units) for units in each] == [["GPU", "GPU.1", "cuda:0"]] * 12
    assert time.monotonic() - began < 60


def test_a_job_that_passes_over_a_unit_holds_up_the_jobs_behind_it_only_shortly(server, monkeypatch):
    """A film works on one unit, a job failed on both others, and one of those came back early. The job is first in line and doesn't
    want that one so soon again. A younger film behind it, which never tried it, waited for as long as the unit was passed over."""
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [_CARD, _INTEL, {"type": "GPU", "id": "GPU.1", "name": "Intel card"}])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    monkeypatch.setattr(unit_rest, "PASS_OVER_SEC", 0.5, raising=False)
    scheduler.STATE.engine_initialized = True
    server.broken = {"cuda:0", "GPU.1"}
    build, film_ends, ran = model_manager._build_engine, threading.Event(), []

    def _build(engine, model, unit):
        try:
            return build(engine, model, unit)
        finally:
            if unit["id"] == "GPU.1":  # another job has tried all units and ends now, so they come back, and they work again
                server.broken = set()
                unit_rest.end_all(scheduler.STATE)

    def _job(name, until=None):
        utils.THREAD_CONTEXT.reset()
        with scheduler.early_task_registration(filename=name), concurrency.model_lock_ctx(priority=False) as (_, unit_id):
            ran.append((name, unit_id))
            if until:
                until.wait(20)

    monkeypatch.setattr(model_manager, "_build_engine", _build)
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(_job, "film", film_ends)]
        poll_until(lambda: ran)
        unit_rest.end_all(scheduler.STATE)
        jobs.append(pool.submit(_job, "failed on two"))
        poll_until(lambda: "GPU.1" in server.loads)
        jobs.append(pool.submit(_job, "younger"))
        all_ran = poll_until(lambda: len(ran) == 3)
        film_ends.set()
        for job in jobs:
            job.result(20)
    assert all_ran and ran[0] == ("film", "GPU") and {name for name, _ in ran[1:]} == {"failed on two", "younger"}


def test_a_job_that_has_a_unit_left_to_try_takes_that_one_however_long_ago_it_tried_the_others(server, monkeypatch):
    """Loading can take minutes on each unit."""
    monkeypatch.setattr(unit_rest, "PASS_OVER_SEC", 0.0)
    utils.THREAD_CONTEXT.units_tried = {"cuda:0": time.monotonic() - 100}
    assert unit_rest.passed_over(scheduler.STATE) == {"cuda:0"}
    scheduler.STATE.hw_pool.queue.remove(_INTEL)
    assert unit_rest.passed_over(scheduler.STATE) == set()
    scheduler.STATE.hw_pool.put(_INTEL)


def test_a_language_detection_pauses_the_film_on_the_other_unit(server, monkeypatch):
    """It counted on the free card. Without it, it must not wait until the film is through."""
    running, info = threading.Event(), SimpleNamespace(language="en", language_probability=1.0, duration=2.0)

    def _build(_engine, _model, unit):
        if unit["id"] in server.broken:
            raise RuntimeError("CUDA failed with error out of memory")
        return SimpleNamespace(transcribe=lambda _path, **_call: (_segments(), info))

    def _segments():
        running.set()
        for number in range(400):
            if "detection" in server.ran:
                return
            threading.Event().wait(0.05)
            yield SimpleNamespace(start=number / 200, end=(number + 1) / 200, text=f"line {number}", words=None)
        server.ran.append("the film's end")

    monkeypatch.setattr(model_manager, "_build_engine", _build)
    with ThreadPoolExecutor(2) as pool:
        film = pool.submit(server.send)
        assert running.wait(20)
        unit_rest.end_all(scheduler.STATE)  # the card has rested, so it looks free
        assert pool.submit(server.send, "/detect-language").result(60).status_code == 200
        assert film.result(60).status_code == 200
    assert server.ran[0] == "detection"


def test_the_only_unit_never_rests(server, monkeypatch):
    """There is nothing to go on to: every job tries it, fails with the reason, and the next one may work."""
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [_CARD])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    assert [server.send().status_code for _ in range(2)] == [500, 500]
    assert [job["status"] for job in server.history] == ["failed", "failed"]
    server.broken.clear()
    assert server.send().status_code == 200
    assert server.loads == ["cuda:0"] * 3


def test_a_job_that_runs_out_of_memory_leaves_the_card_in_the_pool(server, monkeypatch):
    """Only an engine that doesn't load makes a unit rest. A decode that fails may work with the next film."""
    server.broken.clear()

    def _out_of_memory(_path, **_call):
        raise RuntimeError("CUDA failed with error out of memory")

    monkeypatch.setattr(model_manager, "MODEL_POOL", {"cuda:0": SimpleNamespace(transcribe=_out_of_memory)})
    assert server.send().status_code == 500
    assert not scheduler.STATE.resting_units


def test_a_borrowed_unit_never_rests(server, monkeypatch):
    """A detection has it from a paused film, which takes it back and goes on."""
    monkeypatch.setattr(concurrency, "_acquire_unit_for_task", lambda _is_priority: (_CARD, True))
    with pytest.raises(unit_rest.EngineNotLoadedError, match="out of memory"), concurrency.model_lock_ctx(priority=True):
        pass
    assert not scheduler.STATE.resting_units
    assert "cuda:0" in scheduler.STATE.preemptible_units
    assert server.loads == ["cuda:0"]


def test_a_client_that_leaves_while_the_unit_rests_gives_it_back_once(server, monkeypatch):
    """Its detection waited for the film's pause then. The unit was in the pool twice, and two jobs ran on it until a restart."""
    server.broken = {"GPU"}
    running, over, gone = threading.Event(), threading.Event(), threading.Event()

    def _film():
        utils.THREAD_CONTEXT.reset()
        with scheduler.early_task_registration(filename="film"), concurrency.model_lock_ctx():
            running.set()
            over.wait(20)  # a long step, without a look for a pause

    def _question():
        utils.THREAD_CONTEXT.reset()
        utils.THREAD_CONTEXT.client_gone = gone
        with scheduler.early_task_registration(filename="question", is_priority=True):
            scheduler.wait_for_priority()
            with concurrency.model_lock_ctx():
                pass

    state = scheduler.STATE
    monkeypatch.setattr(state, "active_sessions", 2)
    with ThreadPoolExecutor(2) as pool:
        film = pool.submit(_film)
        assert running.wait(20)
        question = pool.submit(_question)
        assert poll_until(lambda: "GPU" in state.resting_units and state.priority_requests, timeout=20)
        gone.set()
        with pytest.raises(scheduler.abandoned.JobAbandoned):
            question.result(20)
        assert (state.hw_pool.qsize(), list(state.resting_units)) == (0, ["GPU"])
        over.set()
        film.result(20)
    unit_rest.end_all(state)
    assert sorted(unit["id"] for unit in state.hw_pool.queue) == ["GPU", "cuda:0"]
    assert state.priority_requests == 0 and not any(state.unit_priority_requests.values())
