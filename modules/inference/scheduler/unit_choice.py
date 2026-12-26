"""Which idle unit a task takes, when more than one is free.

The pool is a FIFO: a unit comes off the head and a released unit goes back on the tail.
That rotation is blind to what a unit can run. On a host with a CUDA card and an Intel
iGPU the pool holds both -- deliberately, so vocal isolation can use the iGPU while
CTranslate2 decodes on the card -- and every auto-detect request runs language detection
before transcription. Detection takes the CUDA unit and returns it to the tail; the
transcription then takes the head, which is now the Intel unit, on which FASTER-WHISPER
has no backend and loads a second model on the CPU.

Measured on an RTX 3080 laptop (2026-09-11): every transcription ran at CPU speed, twenty
times slower than the same clip on the card it was sitting next to, while the startup
banner reported CUDA throughout -- the banner describes the first unit, not the one a task
lands on. Per-clip language detection went from 220 ms to 6 s for the same reason.

The v1.3.0 decision to keep the non-drivable unit in the pool stands: when the drivable
unit is busy, a task landing on the other one still finishes, and two tasks run where one
did. What changes is only the case where a drivable unit is *idle* -- it is preferred, so
the CPU fallback happens under load and never by rotation.

Among drivable idle units the fastest kind wins (engine_registry.AUTO_DEVICE_PRIORITY), with
FIFO order kept between units of the same kind. That matters once an engine can drive more
than one vendor: PARAKEET runs on the CUDA card *and* on the Intel iGPU through OpenVINO, and
plain rotation would hand every other task to the iGPU -- measured at 9x real time there
against 123x on the card beside it (RTX 3080 laptop + UHD Graphics, 2026-10-09). It is the
same reasoning as above, one step further: the pool still uses every unit under load, and
idle work goes where it runs fastest. For INTEL-WHISPER on a GPU+NPU host it means an idle
GPU is preferred to an idle NPU, which the same priority order already states.
"""

import queue
from collections.abc import Collection

from modules.core import config, engine_registry
from modules.monitoring import prometheus


def take_idle_unit(pool: queue.Queue, passed_over: Collection[str] = ()) -> dict:
    """Take an idle unit from ``pool``, but none of ``passed_over``, preferring one the ASR engine can drive.

    Raises :class:`queue.Empty` when no other is idle, exactly as ``pool.get(block=False)``
    did, so callers keep their existing handling. Done under the queue's own mutex with the
    same bookkeeping ``Queue.get`` performs, so a concurrent taker sees a consistent pool.
    """
    with pool.mutex:
        units = [unit for unit in pool.queue if unit["id"] not in passed_over]
        if not units:
            raise queue.Empty
        chosen = _best(units)
        pool.queue.remove(chosen)
        pool.not_full.notify()
    prometheus.unit_taken(chosen["id"])
    return chosen


def _best(units: list[dict]) -> dict:
    drivable = [unit for unit in units if _drivable(unit)]
    # min() returns the first of equal keys, so same-type units keep their FIFO rotation.
    return min(drivable, key=_speed_rank) if drivable else units[0]


def give_back(pool: queue.Queue, unit: dict) -> None:
    """Put a unit its job is done with back in ``pool``."""
    prometheus.unit_freed(unit["id"])
    pool.put(unit)


def _drivable(unit: dict) -> bool:
    """Whether the engine that would serve on ``unit`` can actually execute there."""
    engine = config.engine_for_unit(unit)
    return engine_registry.engine_supports_unit(engine, unit.get("type", ""))


def _speed_rank(unit: dict) -> int:
    """Position of the unit's type in the hardware preference order; unknown types last."""
    unit_type = str(unit.get("type") or "").upper()
    order = engine_registry.AUTO_DEVICE_PRIORITY
    return order.index(unit_type) if unit_type in order else len(order)
