"""A unit whose engine didn't load rests for a while, so the next jobs don't fail on it one after the other.

It was free again at once, and as the fastest unit it got every job while a working one was idle. A unit that rests isn't in the
pool, as if a job had it: the line, the idle check and a language detection's request for a pause need to know nothing more.
"""

import functools
import logging
import threading
import time
from collections.abc import Collection

from modules.core import config, utils
from modules.inference.scheduler import unit_choice
from modules.monitoring import prometheus

logger = logging.getLogger(__name__)

#: How long a unit rests (s). Then a job tries it again, and goes on to another unit if it still doesn't load.
REST_SEC = 300.0

#: How long a job passes over a unit it just tried, when that's back already and all others work (s). The jobs behind it wait too.
PASS_OVER_SEC = 30.0


class EngineNotLoadedError(RuntimeError):
    """The unit's engine didn't load. The text is what the client gets."""


def _tried_units() -> dict[str, float]:
    """The units that didn't load for this job, each with the time."""
    return getattr(utils.THREAD_CONTEXT, "units_tried", None) or {}


def passed_over(state) -> set[str]:
    """The units this job doesn't take now, because they didn't load for it. Another job can bring them back before their rest is over:
    with three broken units and several jobs, one job loaded up to 19 times before its client got the error.

    A unit it hasn't tried comes first. When all of those rest, they come back now: no job works on one of them, so there's nothing
    else to wait for. When they all work, the job takes one it has tried again, but not within PASS_OVER_SEC.
    """
    tried = _tried_units()
    _end_if_all_others_rest(state, set(tried))
    if any(unit["id"] not in tried for unit in list(state.hw_pool.queue)):
        return set(tried)
    return {unit_id for unit_id, at in tried.items() if time.monotonic() - at < PASS_OVER_SEC}


def _end_if_all_others_rest(state, tried: set[str]) -> None:
    with state.cond:
        unit_ids = {unit["id"] for unit in config.HARDWARE_UNITS} - tried
        if tried and unit_ids <= set(state.resting_units):
            _end_some(state, unit_ids)


def begin(state, unit: dict, tried: Collection[str]) -> bool:
    """Keep ``unit``, which the calling job holds, out of the pool. False if the job has ``tried`` all others: then it ends.

    When all others rest, they come back too: with none that works, the next job tries them all. One of them that this job
    hasn't tried may work again by now, so then ``unit`` rests all the same, and the job goes on to that one.
    """
    with state.cond:
        others = {other["id"] for other in config.HARDWARE_UNITS} - {unit["id"]}
        if others <= set(state.resting_units):
            end_all(state)
        if others <= set(tried):  # also when another job has one of them right now, or this job would go round again
            return False
        prometheus.unit_freed(unit["id"])  # no job has it
        timer = threading.Timer(REST_SEC, functools.partial(_end, state, unit))
        timer.daemon = True
        state.resting_units[unit["id"]] = (unit, timer)
        state.accel_limit -= 1
        timer.start()
    logger.warning(
        "[Engine] %s couldn't load its engine. Jobs go to the other units, and it's tried again in %.0f s.", unit["id"], REST_SEC
    )
    return True


def end_all(state) -> None:
    """Every unit that rests goes back to the pool."""
    with state.cond:
        _end_some(state, set(state.resting_units))


def _end_some(state, unit_ids: set[str]) -> None:
    for unit_id in unit_ids:
        unit, timer = state.resting_units[unit_id]
        timer.cancel()
        _end(state, unit)


def _end(state, unit: dict) -> None:
    with state.cond:
        if state.resting_units.pop(unit["id"], None) is None:
            return
        state.accel_limit += 1
        unit_choice.give_back(state.hw_pool, unit)
        state.model_lock.release()
        state.cond.notify_all()
