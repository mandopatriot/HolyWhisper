"""A question that borrowed a film's unit gives it back in one step, or the film goes on while the unit is still lent out."""

import threading
import time

import pytest

from modules.core import config, utils
from modules.inference import scheduler
from modules.inference.runtime import concurrency

UNIT = {"id": "CPU", "type": "CPU", "name": "Host CPU"}


@pytest.fixture(name="state")
def fixture_state(monkeypatch):
    """A film on the one unit, and a question in line that asked it to pause."""
    monkeypatch.setattr(config, "HARDWARE_UNITS", [UNIT])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    state = scheduler.STATE
    film = {"task_id": "film", "status": "active", "unit_id": "CPU", "is_priority": False, "progress": 1, "stage": "x"}
    state.task_registry.update({"film": film, "question": {"task_id": "question", "status": "queued", "is_priority": True}})
    getattr(scheduler, "_request_pause_for_target")("CPU")
    state.unit_priority_requests = {"CPU": 1}
    state.priority_requests = 1
    return state


def _as_task(name, work):
    def run():
        utils.THREAD_CONTEXT.reset()
        utils.THREAD_CONTEXT.task_id = name
        work()

    return threading.Thread(target=run, daemon=True)


def test_the_film_waits_until_its_unit_is_back(state, monkeypatch):
    """The question's thread loses its turn between the two steps."""
    tell = scheduler.update_task_metadata

    def _slow(**fields):
        tell(**fields)
        if fields.get("status") == "post-processing":
            time.sleep(0.3)

    def _question():
        utils.THREAD_CONTEXT.is_priority = True
        utils.THREAD_CONTEXT.target_unit_id = "CPU"
        while not getattr(concurrency, "_try_borrow_preemptible_unit")():
            time.sleep(0.001)
        scheduler.update_task_metadata(status="active", unit_id="CPU")
        time.sleep(0.05)
        getattr(concurrency, "_cleanup_unit_after_task")(UNIT, True)
        scheduler.release_priority()

    monkeypatch.setattr(scheduler, "update_task_metadata", _slow)
    threads = [_as_task("film", getattr(concurrency, "_check_preemption")), _as_task("question", _question)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    assert state.task_registry["film"]["status"] == "active"
    assert not state.preemptible_units, "a next question would borrow the unit while the film runs on it"
