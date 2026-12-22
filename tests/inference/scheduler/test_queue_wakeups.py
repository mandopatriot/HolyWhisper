"""A waiting job wakes when something changed for it, not because another one waits.

The waits here never time out, so only a wake-up ends them: a missing one fails the test, however fast the
machine is. What is counted are the turns of the wait loop, never seconds.
"""

import threading
from types import SimpleNamespace

import pytest

from modules.core import utils
from modules.inference import scheduler
from modules.inference.runtime import model_manager
from modules.inference.scheduler import abandoned
from tests.polling_helpers import poll_until

_UNITS = [{"id": f"CPU-{index}", "type": "CPU", "name": f"CPU {index}"} for index in range(2)]


@pytest.fixture(name="line")
def _line(monkeypatch):
    """Two units and jobs that want one. ``started`` has them in the order they got it, ``turns`` counts the wait loop's."""
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", list(_UNITS))
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    monkeypatch.setattr(model_manager, "MODEL_POOL", {unit["id"]: SimpleNamespace() for unit in _UNITS})
    monkeypatch.setattr(model_manager, "PREPROCESSOR_POOL", {unit["id"]: SimpleNamespace() for unit in _UNITS})
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", lambda _task: None)
    state = SimpleNamespace(started=[], ended=[], turns=0, threads=[], events=[])
    wait, earlier = scheduler.STATE.cond.wait, scheduler.has_earlier_task

    def _counted(*args, **kwargs):
        state.turns += 1
        return earlier(*args, **kwargs)

    monkeypatch.setattr(scheduler.STATE.cond, "wait", lambda timeout=None: wait(60 if timeout else timeout))
    monkeypatch.setattr(scheduler, "has_earlier_task", _counted)

    def _job(name, unit_until, job_until, gone):
        utils.THREAD_CONTEXT.reset()
        utils.THREAD_CONTEXT.client_gone = gone
        try:
            with model_manager.early_task_registration(filename=name):
                with model_manager.model_lock_ctx(priority=False):
                    state.started.append(name)
                    assert unit_until.wait(20)
                assert job_until.wait(20)
        except abandoned.JobAbandoned:
            pass
        state.ended.append(name)

    def _start(target, *events):
        state.events += events
        state.threads.append(threading.Thread(target=target))
        state.threads[-1].start()

    def _add(name, unit_until, job_until=None, gone=None):
        """Start a job that keeps its unit until ``unit_until`` and ends at ``job_until``. The next one added comes after it."""
        job_until = job_until or unit_until
        _start(lambda: _job(name, unit_until, job_until, gone), unit_until, job_until)
        assert poll_until(lambda: any(task["filename"] == name for task in tuple(scheduler.STATE.task_registry.values())))

    def _all_gone():
        with scheduler.STATE.cond:
            scheduler.STATE.cond.notify_all()
        return not any(thread.is_alive() for thread in state.threads)

    state.start, state.add = _start, _add
    yield state
    for event in state.events:
        event.set()
    assert poll_until(_all_gone, timeout=20)  # or they'd go on in the next test's scheduler


def _done():
    """An event that has happened already."""
    event = threading.Event()
    event.set()
    return event


def _fill(line, waiting):
    """Two jobs that run and ``waiting`` more in line. Returns the event that ends the two."""
    finish = threading.Event()
    for name in ("running 0", "running 1"):
        line.add(name, finish)
        assert poll_until(lambda name=name: name in line.started)
    for index in range(waiting):
        line.add(f"waiting {index}", _done())
    assert poll_until(lambda: scheduler.STATE.queued_sessions == waiting)
    with scheduler.STATE.cond:  # the last one has let go of it, so it waits too
        return finish


def test_jobs_that_only_wait_leave_each_other_alone(line):
    """20 jobs wait and nothing changes: not one turn of the wait loop. They used to wake each other without end."""
    finish = _fill(line, 20)
    before = line.turns
    assert not poll_until(lambda: line.turns > before, timeout=0.5)
    finish.set()
    assert poll_until(lambda: len(line.ended) == 22, timeout=20)


def test_every_job_gets_its_turn_in_order_and_with_few_wake_ups(line):
    """A job wakes the line when it starts, frees its unit and ends, so 30 jobs need no more than 4 looks a job and change."""
    _fill(line, 30).set()
    assert poll_until(lambda: len(line.ended) == 32, timeout=20)
    assert line.started[2:] == [f"waiting {index}" for index in range(30)]
    assert line.turns <= 32 + 4 * sum(range(33))


def test_a_free_unit_wakes_the_next_job_before_the_last_one_has_ended(line, monkeypatch):
    """The job that ran goes on after its unit is free (it writes the subtitles), and the next one doesn't wait for that.

    The new status already wakes the next job. Here it looks right then, a moment before the unit is back.
    """
    free, end, update = threading.Event(), threading.Event(), scheduler.update_task_metadata

    def _update(**kwargs):
        before = line.turns
        update(**kwargs)
        if kwargs["status"] == "post-processing":
            poll_until(lambda: line.turns > before, timeout=1)

    monkeypatch.setattr(scheduler, "update_task_metadata", _update)
    line.add("holds a unit", threading.Event())
    line.add("runs", free, end)
    assert poll_until(lambda: len(line.started) == 2)
    line.add("next", _done())
    assert poll_until(lambda: scheduler.STATE.queued_sessions == 1)
    free.set()
    assert poll_until(lambda: "next" in line.started)
    assert "runs" not in line.ended


@pytest.mark.parametrize("ahead", ["starts", "fails", "is a detection that needs no unit"])
def test_the_job_ahead_lets_the_next_one_go(line, ahead):
    """A unit is free, but an earlier job that is still being prepared comes first. The next one goes as soon as that one is out of its way."""
    prepared, end = threading.Event(), threading.Event()
    detection = ahead.startswith("is a detection")

    def _ahead():
        utils.THREAD_CONTEXT.reset()
        with pytest.raises(RuntimeError), model_manager.early_task_registration(filename="ahead", is_priority=detection):
            if detection:
                scheduler.wait_for_priority()
            assert prepared.wait(20)
            if ahead == "starts":
                with model_manager.model_lock_ctx(priority=False):
                    assert end.wait(20)
            raise RuntimeError("no audio")

    line.start(_ahead, prepared, end)
    assert poll_until(lambda: scheduler.STATE.priority_requests == detection and scheduler.STATE.task_registry)
    line.add("next", _done())
    assert poll_until(lambda: scheduler.STATE.queued_sessions == 1)
    assert not line.started
    prepared.set()
    assert poll_until(lambda: line.started == ["next"])


def test_a_job_whose_client_left_doesn_t_hold_the_ones_behind_it(line):
    """It leaves the line at the next change, without a unit, and the others go on."""
    gone, finish = threading.Event(), threading.Event()
    for name in ("running 0", "running 1"):
        line.add(name, finish)
    assert poll_until(lambda: len(line.started) == 2)
    line.add("first", _done())
    line.add("left", _done(), gone=gone)
    line.add("last", _done())
    assert poll_until(lambda: scheduler.STATE.queued_sessions == 3)
    gone.set()
    finish.set()
    assert poll_until(lambda: len(line.ended) == 5)
    assert line.started[2:] == ["first", "last"]
