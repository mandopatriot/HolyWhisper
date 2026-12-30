"""Counters for Prometheus, written out in its text format (0.0.4) for GET /metrics.

A label only ever holds a value this module or the hardware list chose: job type, result, engine,
device and unit. Nothing a client sends (file names, paths, titles, languages) may reach one.
"""

import math
import sys
import threading
import time
from collections import Counter

from modules.core import config
from modules.monitoring import execution_status

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
_TYPES = {"Transcription": "transcription", "Translation": "translation", "Language Detection": "language_detection"}

_LOCK = threading.Lock()
# Counters keyed by their label text, except _BUSY and _HELD_SINCE, which are by unit id.
_JOBS: Counter = Counter()
_COMPLETED: Counter = Counter()
_JOB_SEC: Counter = Counter()
_AUDIO_SEC: Counter = Counter()
_BUSY: Counter = Counter()  # without the hold still running
_HELD_SINCE: dict[str, float] = {}


def unit_taken(unit_id: str) -> None:
    """A job took this unit out of the pool. One borrowed from a paused job was already taken."""
    with _LOCK:
        _HELD_SINCE[unit_id] = time.monotonic()


def unit_freed(unit_id: str) -> None:
    """The unit goes back to the pool."""
    with _LOCK:
        now = time.monotonic()
        _BUSY[unit_id] += now - _HELD_SINCE.pop(unit_id, now)


def job_ended(task: dict) -> None:
    """Count an archived task, and a completed one's times as the history shows them."""
    kind, result = _TYPES.get(str(task.get("type")), "other"), str(task.get("status"))
    unit = next((unit for unit in config.HARDWARE_UNITS if unit["id"] == task.get("history_unit_id")), None)
    with _LOCK:
        _JOBS[_labels(type=kind, result=result)] += 1
        if result == "completed" and unit:
            labels = _work_labels(kind, unit)
            _COMPLETED[labels] += 1
            _JOB_SEC[labels] += _seconds(task.get("active_elapsed_sec"))
            _AUDIO_SEC[labels] += _seconds(task.get("video_duration"))


def _work_labels(kind: str, unit: dict) -> str:
    """The unit's engine, and the device it really decodes on (the loaded engine's own answer)."""
    models = getattr(sys.modules.get("modules.inference.runtime.model_manager"), "MODEL_POOL", {})
    device = execution_status.asr_execution(unit, models.get(unit["id"]))["device"]
    return _labels(type=kind, engine=config.engine_for_unit(unit), device=device)


def _seconds(value) -> float:
    """A time that can be added up: a bad one (None, NaN) would spoil the counter until a restart."""
    return value if isinstance(value, (int, float)) and 0 < value < math.inf else 0


def _labels(**labels: str) -> str:
    pairs = [f'{name}="{_escape(str(value))}"' for name, value in labels.items()]
    return f"{{{','.join(pairs)}}}"


def _escape(value: str) -> str:
    return value.replace("\\", r"\\").replace('"', r"\"").replace("\n", r"\n")


def render(stats: dict) -> str:
    """The whole page. ``stats`` is ``telemetry.get_minimal_stats()``: the counts /status shows."""
    with _LOCK:
        work = _work_series()
        durations = {f"_count{key}": _COMPLETED[key] for key in work} | {f"_sum{key}": _JOB_SEC[key] for key in work}
        audio = {key: _AUDIO_SEC[key] for key in work}
        jobs, busy = _job_series(), _busy_series()
    return "".join(
        (
            _family("jobs_queued", "gauge", "Jobs waiting for a unit.", {"": stats["queued"]}),
            _family("jobs_running", "gauge", "Jobs starting or running.", {"": stats["active"]}),
            _family("jobs_total", "counter", "Jobs ended, by type and result.", jobs),
            _family("job_duration_seconds", "summary", "Time completed jobs took, without queue time.", durations),
            _family("job_audio_seconds_total", "counter", "Audio length of completed jobs.", audio),
            _family("unit_busy_seconds_total", "counter", "Time jobs have held the unit.", busy),
        )
    )


# Every series starts at 0: Prometheus's increase() misses one that first appears with its first job.


def _work_series() -> list[str]:
    known = [_work_labels(kind, unit) for kind in _TYPES.values() for unit in config.HARDWARE_UNITS]
    return list(dict.fromkeys([*known, *_COMPLETED]))


def _job_series() -> dict[str, int]:
    pairs = [(kind, result) for kind in (*_TYPES.values(), "other") for result in ("completed", "failed", "cancelled")]
    return {(key := _labels(type=kind, result=result)): _JOBS[key] for kind, result in pairs}


def _busy_series() -> dict[str, float]:
    now = time.monotonic()
    ids = [unit["id"] for unit in config.HARDWARE_UNITS]
    return {_labels(unit=unit_id): _BUSY[unit_id] + now - _HELD_SINCE.get(unit_id, now) for unit_id in ids}


def _family(name: str, kind: str, text: str, series: dict[str, float]) -> str:
    rows = [f"holywhisper_{name}{labels} {round(value, 3)}\n" for labels, value in series.items()]
    return "".join((f"# HELP holywhisper_{name} {text}\n# TYPE holywhisper_{name} {kind}\n", *rows))
