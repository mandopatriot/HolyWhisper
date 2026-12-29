"""A question whose samples gave no answer takes the unit again for the whole file. A film between the two would make it wait for hours."""

import threading
import time
from types import SimpleNamespace

import pytest

from modules.core import config, utils
from modules.inference import scheduler
from modules.inference.pipeline import language_detection
from modules.inference.runtime import concurrency, model_manager
from tests.polling_helpers import poll_until

UNIT = {"id": "CPU", "type": "CPU", "name": "Host CPU"}


@pytest.fixture(name="state")
def fixture_state(monkeypatch):
    """One unit, a film that has it, and a question that asked it to pause."""
    monkeypatch.setattr(config, "HARDWARE_UNITS", [UNIT])
    monkeypatch.setattr(config, "ENABLE_LD_PREPROCESSING", False)
    monkeypatch.setattr(model_manager, "MODEL_POOL", {"CPU": SimpleNamespace()})
    monkeypatch.setattr(model_manager, "PREPROCESSOR_POOL", {"CPU": SimpleNamespace()})
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    state = scheduler.STATE
    film = {"task_id": "film", "status": "active", "unit_id": "CPU", "is_priority": False, "progress": 1, "stage": "x"}
    state.task_registry.update({"film": film, "question": {"task_id": "question", "status": "queued", "is_priority": True}})
    state.priority_requests = 1
    return state


def _as_task(name, work):
    def run():
        utils.THREAD_CONTEXT.reset()
        utils.THREAD_CONTEXT.task_id = name
        work()

    return threading.Thread(target=run, daemon=True)


def _ask(monkeypatch, order, *, unit=None, during_samples=lambda: None):
    """The question's thread: samples without an answer, then the whole file, a moment later."""

    def _no_answer(*_):
        order.append("samples")
        during_samples()

    def _whole_file(*_):
        time.sleep(0.3)
        with model_manager.model_lock_ctx():
            order.append("whole file")

    def _question():
        utils.THREAD_CONTEXT.is_priority = True
        utils.THREAD_CONTEXT.target_unit_id = unit
        getattr(language_detection, "_execute_batch_scan")("film.mkv", [0], model_manager, 1)
        scheduler.release_priority()

    monkeypatch.setattr(language_detection, "_step_create_montage", lambda *_: None)
    monkeypatch.setattr(language_detection, "_step_run_inference", _no_answer)
    monkeypatch.setattr(language_detection, "_detect_on_whole_file", _whole_file)
    return _as_task("question", _question)


def _finish(*threads):
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()


def test_a_paused_film_waits_for_the_second_try_too(state, monkeypatch):
    """It went on after the samples, nobody asked it to pause again, and the question waited for its end."""
    order = []
    state.hw_pool.get_nowait()
    state.model_lock.acquire()
    getattr(scheduler, "_request_pause_for_target")("CPU")
    state.unit_priority_requests = {"CPU": 1}

    def _film():
        getattr(concurrency, "_check_preemption")()
        order.append("film")
        getattr(concurrency, "_cleanup_unit_after_task")(UNIT, False)

    threads = [_as_task("film", _film), _ask(monkeypatch, order, unit="CPU")]
    for thread in threads:
        thread.start()
    _finish(*threads)
    assert order == ["samples", "whole file", "film"]


def test_a_film_in_line_doesnt_start_between_the_two(state, monkeypatch):
    """The unit is free for a moment there."""
    order = []
    state.task_registry["film"].update(status="queued", unit_id=None)

    def _film():
        with model_manager.model_lock_ctx():
            order.append("film")

    film = _as_task("film", _film)

    def _film_comes():
        film.start()
        assert poll_until(lambda: state.queued_sessions == 1, timeout=5)

    question = _ask(monkeypatch, order, during_samples=_film_comes)
    question.start()
    _finish(question, film)
    assert order == ["samples", "whole file", "film"]
