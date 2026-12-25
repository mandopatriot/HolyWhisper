"""Films, short requests and language checks in a random order, on units that sometimes don't load, with clients that leave.

Whatever comes together: no job hangs, no unit has two jobs, and every counter is back where it was when all are through.
"""

import contextlib
import random
import threading
import time
from types import SimpleNamespace

import pytest

from modules.core import config, utils
from modules.inference import scheduler
from modules.inference.runtime import concurrency, model_manager, unit_rest

UNITS = [{"type": kind, "id": unit_id, "name": unit_id} for kind, unit_id in (("CUDA", "cuda:0"), ("GPU", "GPU"), ("NPU", "NPU"))]


class _Server:
    """The scheduler over ``units``, where a load fails now and then. ``clashes`` has the units two jobs were on at once."""

    def __init__(self, dice, monkeypatch):
        self.dice, self.units = dice, UNITS[: dice.choice([1, 2, 2, 3])]
        self.fails = dice.choice([0, 0.2, 0.6])
        self.on, self.clashes, self.lock = set(), [], threading.Lock()
        monkeypatch.setattr(config, "HARDWARE_UNITS", self.units)
        monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
        monkeypatch.setattr(scheduler.history_manager, "log_completed_task", lambda _task: None)
        monkeypatch.setattr(model_manager, "MODEL_POOL", {})
        monkeypatch.setattr(model_manager, "PREPROCESSOR_POOL", {unit["id"]: SimpleNamespace(lock=None) for unit in self.units})
        monkeypatch.setattr(model_manager, "LAST_INIT_ERROR", {})
        monkeypatch.setattr(model_manager, "init_unit", self._load)
        monkeypatch.setattr(model_manager, "bring_back", lambda _unit: None)
        monkeypatch.setattr(unit_rest, "REST_SEC", 0.05)

    def _load(self, unit):
        time.sleep(self.dice.random() * 0.003)
        if self.dice.random() >= self.fails:
            model_manager.MODEL_POOL[unit["id"]] = SimpleNamespace(engine_type="FASTER-WHISPER")

    @contextlib.contextmanager
    def _working_on(self, unit_id):
        with self.lock:
            self.clashes += [unit_id] if unit_id in self.on else []
            self.on.add(unit_id)
        try:
            time.sleep(0.002)
        finally:
            with self.lock:
                self.on.discard(unit_id)
        yield

    def job(self, name, gone, steps):
        """A language check if ``steps`` is 0, else a film or a short request that looks for a pause that many times."""
        utils.THREAD_CONTEXT.reset()
        utils.THREAD_CONTEXT.client_gone = gone
        scheduler.increment_active_session()
        try:
            with scheduler.early_task_registration(filename=name, is_priority=not steps):
                if steps:
                    scheduler.update_task_metadata(short=steps < 4)
                else:
                    scheduler.wait_for_priority()
                with concurrency.model_lock_ctx() as (_model, unit_id):
                    for _ in range(steps or 2):
                        with self._working_on(unit_id):
                            getattr(concurrency, "_check_preemption")()
        except (unit_rest.EngineNotLoadedError, scheduler.abandoned.JobAbandoned):
            pass
        finally:
            scheduler.decrement_active_session()


@pytest.mark.parametrize("seed", range(8))
def test_every_job_ends_and_every_unit_comes_back_once(monkeypatch, seed):
    """The seed is the test's name, so a red one can be run again. The threads' order still differs a little each time."""
    dice = random.Random(seed)
    server = _Server(dice, monkeypatch)
    threads, timers = [], []
    for number in range(dice.randrange(10, 25)):
        gone = threading.Event()
        steps = 0 if dice.random() < 0.4 else dice.randrange(1, 20)
        threads.append(threading.Thread(target=server.job, args=(f"job {number}", gone, steps), daemon=True))
        threads[-1].start()
        if dice.random() < 0.3:
            timers.append(threading.Timer(dice.random() * 0.15, gone.set))
            timers[-1].start()
        time.sleep(dice.random() * 0.01)
    end = time.monotonic() + 40
    for thread in [*threads, *timers]:
        thread.join(max(0.0, end - time.monotonic()))
    assert not [thread.name for thread in threads if thread.is_alive()]
    state = scheduler.STATE
    unit_rest.end_all(state)
    assert not server.clashes
    assert sorted(unit["id"] for unit in state.hw_pool.queue) == sorted(unit["id"] for unit in server.units)
    assert getattr(state.model_lock, "_value") == state.accel_limit == len(server.units)
    assert (state.priority_requests, state.queued_sessions, state.active_sessions) == (0, 0, 0)
    assert not (state.preemptible_units or state.task_arrival_order or any(getattr(state, "unit_priority_requests", {}).values()))
