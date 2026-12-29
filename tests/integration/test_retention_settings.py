"""The two retention settings the dashboard can change, through the real route to where they are used."""

import os
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config
from modules.monitoring import telemetry

_ADMIN_HEADERS = {"Origin": "http://localhost", "Host": "localhost"}
#: The loop takes a point every 2 seconds.
_POINTS_PER_HOUR = 1800


@pytest.fixture(autouse=True)
def retention_from_the_start(monkeypatch):
    """The server started with 1 hour and 7 days, and a test's change ends with the test."""
    for name, value in (("TELEMETRY_RETENTION_HOURS", 1), ("LOG_RETENTION_DAYS", 7)):
        monkeypatch.setenv(name, str(value))
        monkeypatch.setattr(config, name, value)


def _change(client, **settings):
    """Save the settings as the dashboard does."""
    assert client.post("/system/settings", json=settings, headers=_ADMIN_HEADERS).status_code == 200


def _run_telemetry_loop(monkeypatch, pauses):
    """Run the loop in this thread, one of ``pauses`` after each cycle, and return the points kept after each."""
    kept = []
    with mock.patch.object(telemetry.threading, "Thread") as thread:
        stop = telemetry.start_telemetry_loop()

    def pause(_seconds):
        kept.append(len(telemetry.TELEMETRY_HISTORY))
        pauses[len(kept) - 1]()
        if len(kept) == len(pauses):
            stop.set()

    monkeypatch.setattr(telemetry, "time", SimpleNamespace(time=lambda: 0.0, sleep=pause))
    monkeypatch.setattr(telemetry, "utils", mock.MagicMock())
    monkeypatch.setattr(telemetry, "metrics_discovery", mock.MagicMock())
    stop.clear()
    thread.call_args.kwargs["target"]()
    return kept


def test_a_changed_telemetry_retention_is_applied_by_the_running_loop(client, monkeypatch):
    """More hours keep more points from the next cycle on, and fewer hours drop the surplus at once."""
    monkeypatch.setattr(telemetry, "TELEMETRY_HISTORY", telemetry.deque({} for _ in range(_POINTS_PER_HOUR)))

    def back_to_one_hour():
        telemetry.TELEMETRY_HISTORY.extend({} for _ in range(1000))
        _change(client, telemetry_retention_hours=1)

    pauses = [lambda: _change(client, telemetry_retention_hours=2), back_to_one_hour, lambda: None]
    assert _run_telemetry_loop(monkeypatch, pauses) == [_POINTS_PER_HOUR, _POINTS_PER_HOUR + 1, _POINTS_PER_HOUR]


def test_changed_log_days_count_for_the_next_cleanup(client, monkeypatch, tmp_path):
    """POST /system/cleanup keeps rotated logs for the days set on the dashboard, not for those from the start."""
    old, new = tmp_path / "whisper_pro.log.old", tmp_path / "whisper_pro.log"
    for path, days in ((old, 5), (new, 0)):
        path.write_text("line", encoding="utf-8")
        written = time.time() - days * 86400
        os.utime(path, (written, written))
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
    with mock.patch("modules.core.utils.purge_temporary_assets"):
        client.post("/system/cleanup", headers=_ADMIN_HEADERS)
        assert old.exists()
        _change(client, log_retention_days=3)
        client.post("/system/cleanup", headers=_ADMIN_HEADERS)
    assert new.exists() and not old.exists()
