"""
Edge case tests for the History Manager.
"""

import json
import threading
from unittest import mock

from modules.monitoring import history_manager


def test_history_manager_corrupt_file(tmp_path, monkeypatch):
    """Test history manager behavior with corrupt JSON files."""
    corrupt_file = tmp_path / "corrupt_history.json"
    with open(corrupt_file, "w", encoding="utf-8") as f:
        f.write("invalid json")

    with mock.patch("modules.monitoring.history_manager.HISTORY_FILE", str(corrupt_file)):
        monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
        history_manager.ensure_loaded()
        assert not history_manager.HISTORY_CACHE


def test_history_manager_migration_fallback(tmp_path, monkeypatch):
    """Test history manager behavior when the history file is missing."""
    migration_file = tmp_path / "old_history.json"
    history = [{"task_id": "old"}]
    with open(migration_file, "w", encoding="utf-8") as f:
        json.dump(history, f)

    with mock.patch("modules.monitoring.history_manager.HISTORY_FILE", str(migration_file)):
        monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
        history_manager.ensure_loaded()
        assert history_manager.HISTORY_CACHE == history


def test_history_manager_flush_error(monkeypatch):
    """Test history manager resilience to flush errors."""
    with mock.patch("builtins.open", side_effect=OSError("Disk Full")):
        monkeypatch.setattr(history_manager, "HISTORY_CACHE", [{"data": 1}])
        # Should not raise exception
        history_manager.flush_history()


def test_analytics_lock_prevents_load_update_race(tmp_path, monkeypatch):
    """Overlapping ensure_analytics_loaded and update_analytics should keep cache/file consistent."""
    analytics_file = tmp_path / "analytics_stats.json"
    with open(analytics_file, "w", encoding="utf-8") as f:
        json.dump({}, f)

    task = {
        "status": "completed",
        "video_duration": 3.0,
        "type": "Transcription",
        "completed_at": "2026-07-07 10:00:00",
        "request_json": {},
    }

    # monkeypatch restores the previous cache values on teardown.
    monkeypatch.setattr(history_manager, "ANALYTICS_CACHE", None)
    monkeypatch.setattr(history_manager, "STATS_CACHE", None)
    monkeypatch.setattr(history_manager, "STATS_CACHE_DATE", None)

    with mock.patch("modules.monitoring.history_manager.ANALYTICS_FILE", str(analytics_file)):

        def load_worker():
            history_manager.ensure_analytics_loaded()

        def update_worker():
            history_manager.update_analytics(task)

        t1 = threading.Thread(target=load_worker)
        t2 = threading.Thread(target=update_worker)
        t1.start()
        t2.start()
        t1.join(timeout=2)
        t2.join(timeout=2)

        assert not t1.is_alive()
        assert not t2.is_alive()
        assert history_manager.ANALYTICS_CACHE is not None
        with open(analytics_file, "r", encoding="utf-8") as f:
            persisted = json.load(f)
        assert persisted.get("2026-07-07", {}).get("count", 0) >= 1


def test_jobs_that_end_together_leave_a_whole_history(tmp_path, monkeypatch):
    """A stop ends several jobs at once. The second one emptied the file the first was still writing, and the next start lost it all."""
    history_file = tmp_path / "task_history.json"
    old = [{"task_id": f"old{number}", "text": "x" * 500} for number in range(3)]
    history_file.write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.setattr(history_manager, "HISTORY_FILE", str(history_file))
    monkeypatch.setattr(history_manager, "HISTORY_CACHE", list(old))
    monkeypatch.setattr(history_manager, "MAX_HISTORY_DISK", 3)
    monkeypatch.setattr(history_manager, "update_analytics", lambda task: None)
    halfway, second_is_done = threading.Event(), threading.Event()
    dump = json.dump

    def slow_first_dump(data, file, **options):
        """The first writer stops halfway until the second is done, or for as long as a second that waits for it needs."""
        if halfway.is_set():
            dump(data, file, **options)
            return
        text = json.dumps(data, **options)
        file.write(text[:800])
        file.flush()
        halfway.set()
        second_is_done.wait(1)
        file.write(text[800:])

    def job(name):
        """One job that ends."""
        history_manager.log_completed_task({"task_id": name, "status": "cancelled", "result": {}})

    monkeypatch.setattr(history_manager.json, "dump", slow_first_dump)
    first = threading.Thread(target=job, args=("first",))
    first.start()
    assert halfway.wait(5)
    second = threading.Thread(target=job, args=("second",))
    second.start()
    second.join(0.5)
    second_is_done.set()
    first.join(5)
    second.join(5)

    assert [task["task_id"] for task in json.loads(history_file.read_text(encoding="utf-8"))] == ["second", "first", "old0"]
