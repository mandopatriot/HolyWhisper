"""Scenario helpers split from test_priority_concurrency.py."""

import threading
import time
from unittest import mock

from modules.core import utils
from modules.inference import scheduler
from modules.inference.runtime import model_manager
from tests.inference.scheduler.priority.test_priority_concurrency import helper_run_priority, helper_run_transcription
from tests.polling_helpers import poll_until

# Scenarios that need threads at a given point wait for it (poll_until, an Event, a Barrier)
# rather than sleeping a fixed time: under full-suite load a fixed head start did not hold, and
# test_detectlang_uses_parallel_priority_units_when_two_asr_yielded failed now and then.


def _running(events, prefix):
    """How many of the ``prefix`` threads have reported a unit."""
    return sum(1 for e in list(events) if e.startswith(prefix) and "_running_on_" in e)


def _run_transcription_until(events, name, stop, step_delay=0.05):
    """A standard task that keeps checking for preemption until the test sets ``stop``."""
    utils.THREAD_CONTEXT.reset()
    model_manager.increment_active_session()
    try:
        with model_manager.early_task_registration(is_priority=False):
            with model_manager.model_lock_ctx() as (_, unit_id):
                events.append(f"transcription_{name}_running_on_{unit_id}")
                while not stop.wait(step_delay):
                    model_manager._check_preemption()
                events.append(f"transcription_{name}_done")
    finally:
        model_manager.decrement_active_session()


def _run_priority_paired(events, name, counters, lock, pair):
    """A priority task that, once on a unit, waits for a second one to be on a unit too.

    The Barrier proves two priority tasks held units at the same moment, whatever the load. If
    only one unit is ever handed out it times out, and the overlap stays at 1.
    """
    utils.THREAD_CONTEXT.reset()
    model_manager.increment_active_session()
    try:
        with model_manager.early_task_registration(is_priority=True):
            model_manager.wait_for_priority()
            events.append(f"priority_{name}_waited")
            with model_manager.model_lock_ctx(priority=True) as (_, unit_id):
                with lock:
                    counters["running_priority"] += 1
                    counters["max_running_priority"] = max(counters["max_running_priority"], counters["running_priority"])
                events.append(f"priority_{name}_running_on_{unit_id}")
                try:
                    pair.wait(timeout=5.0)
                except threading.BrokenBarrierError:
                    events.append(f"priority_{name}_ran_alone")
                with lock:
                    counters["running_priority"] -= 1
                events.append(f"priority_{name}_done")
    finally:
        model_manager.decrement_active_session()


def _exercise_zero_hardware_units_execution():
    """Run the CPU-fallback concurrency scenario and return a compact summary."""
    from modules.inference.scheduler import SchedulerState

    with (
        mock.patch("modules.core.config.HARDWARE_UNITS", []),
        mock.patch("modules.inference.runtime.model_manager.unload_models"),
    ):
        scheduler.STATE = SchedulerState()
        model_manager.MODEL_POOL.clear()
        model_manager.PREPROCESSOR_POOL.clear()
        model_manager.MODEL_POOL["CPU"] = mock.MagicMock()
        model_manager.PREPROCESSOR_POOL["CPU"] = mock.MagicMock()

        events = []
        stop = threading.Event()
        t_trans = threading.Thread(target=_run_transcription_until, args=(events, "1", stop), daemon=True)
        t_p = threading.Thread(target=helper_run_priority, args=(events, "P", 0.1))

        t_trans.start()
        reached = poll_until(lambda: _running(events, "transcription_1") == 1)
        if not reached:
            stop.set()  # let the worker end, so a failed rendezvous fails the test instead of hanging it
        assert reached
        t_p.start()
        t_p.join(timeout=10.0)
        stop.set()  # the transcription ends only after the priority task, whatever the load
        t_trans.join(timeout=10.0)

        return {
            "threads_done": not t_trans.is_alive() and not t_p.is_alive(),
            "priority_on_cpu": "priority_P_running_on_CPU" in events,
            "priority_done_before_transcription": events.index("priority_P_done") < events.index("transcription_1_done"),
        }


def _exercise_priority_non_preemptive():
    """Run the idle-unit priority scenario and return a compact summary."""
    from modules.inference.scheduler import SchedulerState

    hw_list = [{"id": "NPU.0", "type": "NPU", "name": "Intel NPU"}, {"id": "GPU.0", "type": "GPU", "name": "Intel GPU"}]
    with (
        mock.patch("modules.core.config.HARDWARE_UNITS", hw_list),
        mock.patch("modules.inference.runtime.model_manager.unload_models"),
    ):
        scheduler.STATE = SchedulerState()
        model_manager.MODEL_POOL.clear()
        model_manager.PREPROCESSOR_POOL.clear()
        model_manager.MODEL_POOL["NPU.0"] = mock.MagicMock()
        model_manager.PREPROCESSOR_POOL["NPU.0"] = mock.MagicMock()
        model_manager.MODEL_POOL["GPU.0"] = mock.MagicMock()
        model_manager.PREPROCESSOR_POOL["GPU.0"] = mock.MagicMock()

        events = []
        t_trans = threading.Thread(target=helper_run_transcription, args=(events, "1", 3, 0.3))
        t_prio = threading.Thread(target=helper_run_priority, args=(events, "P", 0.1))

        t_trans.start()
        # The transcription must hold NPU.0 first, so the priority task finds GPU.0 idle.
        assert poll_until(lambda: _running(events, "transcription_1") == 1)
        t_prio.start()

        t_trans.join(timeout=10.0)
        t_prio.join(timeout=10.0)

        return {
            "threads_done": not t_trans.is_alive() and not t_prio.is_alive(),
            "priority_on_idle_unit": "priority_P_running_on_GPU.0" in events,
            "no_pause_requested": not scheduler.STATE.pause_requested.is_set()
            and not scheduler.STATE.unit_sync["NPU.0"]["pause_requested"].is_set()
            and not scheduler.STATE.unit_sync["GPU.0"]["pause_requested"].is_set(),
        }


def _exercise_single_unit_matrix(unit):
    """Run the single-unit matrix scenario and return a compact summary."""
    from modules.inference.scheduler import SchedulerState

    hw_list = [unit]
    unit_id = unit["id"]
    with (
        mock.patch("modules.core.config.HARDWARE_UNITS", hw_list),
        mock.patch("modules.inference.runtime.model_manager.unload_models"),
    ):
        scheduler.STATE = SchedulerState()
        model_manager.MODEL_POOL.clear()
        model_manager.PREPROCESSOR_POOL.clear()
        model_manager.MODEL_POOL[unit_id] = mock.MagicMock()
        model_manager.PREPROCESSOR_POOL[unit_id] = mock.MagicMock()

        events = []
        t_std = threading.Thread(target=helper_run_transcription, args=(events, "matrix", 3, 0.2))
        t_pri = threading.Thread(target=helper_run_priority, args=(events, "matrix", 0.1))

        t_std.start()
        time.sleep(0.05)
        t_pri.start()

        t_std.join(timeout=10.0)
        t_pri.join(timeout=10.0)

        return {
            "threads_done": not t_std.is_alive() and not t_pri.is_alive(),
            "priority_running": f"priority_matrix_running_on_{unit_id}" in events,
            "priority_done": "priority_matrix_done" in events,
            "transcription_done": "transcription_matrix_done" in events,
        }


def _exercise_dual_unit_matrix(hw_list):
    """Run the dual-unit matrix scenario and return a compact summary."""
    from modules.inference.scheduler import SchedulerState

    with (
        mock.patch("modules.core.config.HARDWARE_UNITS", hw_list),
        mock.patch("modules.inference.runtime.model_manager.unload_models"),
    ):
        scheduler.STATE = SchedulerState()
        model_manager.MODEL_POOL.clear()
        model_manager.PREPROCESSOR_POOL.clear()
        unit_a = hw_list[0]["id"]
        unit_b = hw_list[1]["id"]
        model_manager.MODEL_POOL[unit_a] = mock.MagicMock()
        model_manager.PREPROCESSOR_POOL[unit_a] = mock.MagicMock()
        model_manager.MODEL_POOL[unit_b] = mock.MagicMock()
        model_manager.PREPROCESSOR_POOL[unit_b] = mock.MagicMock()

        events = []
        t1 = threading.Thread(target=helper_run_transcription, args=(events, "a", 3, 0.2))
        t2 = threading.Thread(target=helper_run_transcription, args=(events, "b", 3, 0.2))
        tp = threading.Thread(target=helper_run_priority, args=(events, "dual", 0.1))

        t1.start()
        t2.start()
        time.sleep(0.08)
        tp.start()

        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        tp.join(timeout=10.0)

        return {
            "threads_done": not t1.is_alive() and not t2.is_alive() and not tp.is_alive(),
            "priority_running": events.count("priority_dual_running_on_" + unit_a) + events.count("priority_dual_running_on_" + unit_b) > 0,
            "priority_done": "priority_dual_done" in events,
            "transcriptions_done": events.count("transcription_a_done") + events.count("transcription_b_done") == 2,
        }


def _exercise_parallel_detectlang_two_asr_yielded():
    """Run the dual-ASR parallel detect-language scenario and return the final state."""
    from modules.inference.scheduler import SchedulerState

    hw_list = [{"id": "NPU.0", "type": "NPU", "name": "Intel NPU"}, {"id": "GPU.0", "type": "GPU", "name": "Intel GPU"}]

    with (
        mock.patch("modules.core.config.HARDWARE_UNITS", hw_list),
        mock.patch("modules.inference.runtime.model_manager.unload_models"),
    ):
        scheduler.STATE = SchedulerState()

        model_manager.MODEL_POOL.clear()
        model_manager.PREPROCESSOR_POOL.clear()
        model_manager.MODEL_POOL["NPU.0"] = mock.MagicMock()
        model_manager.PREPROCESSOR_POOL["NPU.0"] = mock.MagicMock()
        model_manager.MODEL_POOL["GPU.0"] = mock.MagicMock()
        model_manager.PREPROCESSOR_POOL["GPU.0"] = mock.MagicMock()

        events = []
        lock = threading.Lock()
        counters = {"running_priority": 0, "max_running_priority": 0}
        stop = threading.Event()
        pair = threading.Barrier(2)

        t_asr_1 = threading.Thread(target=_run_transcription_until, args=(events, "A1", stop), daemon=True)
        t_asr_2 = threading.Thread(target=_run_transcription_until, args=(events, "A2", stop), daemon=True)
        t_asr_1.start()
        t_asr_2.start()
        # Both ASR tasks hold their units before any priority task arrives.
        reached = poll_until(lambda: _running(events, "transcription_A") == 2)
        if not reached:
            stop.set()  # let the workers end, so a failed rendezvous fails the test instead of hanging it
        assert reached

        prio = [threading.Thread(target=_run_priority_paired, args=(events, f"P{n}", counters, lock, pair)) for n in range(1, 5)]
        for t in prio:
            t.start()
        for t in prio:
            t.join(timeout=12.0)
        stop.set()
        t_asr_1.join(timeout=12.0)
        t_asr_2.join(timeout=12.0)
        t_p1, t_p2, t_p3, t_p4 = prio

        return {
            "prio_threads_done": not t_p1.is_alive() and not t_p2.is_alive() and not t_p3.is_alive() and not t_p4.is_alive(),
            "asr_threads_done": not t_asr_1.is_alive() and not t_asr_2.is_alive(),
            "max_running_priority": counters["max_running_priority"],
            "priority_done_count": events.count("priority_P1_done")
            + events.count("priority_P2_done")
            + events.count("priority_P3_done")
            + events.count("priority_P4_done"),
        }
