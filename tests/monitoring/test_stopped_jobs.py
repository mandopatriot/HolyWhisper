"""What a stop cuts off goes into a small file of its own. Rewriting a full history takes longer than a stop has."""

import json
import os
import threading
from pathlib import Path

import pytest

from modules.inference import stopping
from modules.monitoring import history_manager, stopped_jobs

_OLD = [{"task_id": f"old-{number}", "filename": f"Film {number}.mkv", "status": "completed"} for number in range(3)]


@pytest.fixture(name="history")
def _history(reset_history_cache):
    """A history of three jobs on the disk, not read yet."""
    reset_history_cache.write_text(json.dumps(_OLD), encoding="utf-8")
    yield reset_history_cache
    stopping.REQUESTED.clear()


def _job(task_id: str) -> dict:
    return {"task_id": task_id, "filename": f"{task_id}.mkv", "status": "cancelled", "type": "Transcription"}


def _restart(monkeypatch) -> None:
    """The server's next start."""
    stopping.REQUESTED.clear()
    monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])


def _shown() -> list[str]:
    return [task["task_id"] for task in history_manager.get_history()]


def _saved(history: Path) -> list[str]:
    return [task["task_id"] for task in json.loads(history.read_text(encoding="utf-8"))]


def test_a_stop_saves_its_jobs_without_rewriting_the_history(history, monkeypatch):
    """The next start shows them first, and the next finished job takes them into the history."""
    before = history.read_bytes()
    stopping.REQUESTED.set()
    history_manager.log_completed_task(_job("first"))
    history_manager.log_completed_task(_job("second"))
    assert history.read_bytes() == before

    _restart(monkeypatch)
    assert _shown() == ["second", "first", "old-0", "old-1", "old-2"]
    history_manager.log_completed_task(_job("next"))
    assert _saved(history) == ["next", "second", "first", "old-0", "old-1", "old-2"]
    assert sorted(file.name for file in history.parent.iterdir()) == ["task_history.json"]


def test_a_stop_doesn_t_wait_for_a_save_that_is_under_way(history, monkeypatch):
    """A job that finished just before the stop can still be writing the history."""
    stopping.REQUESTED.set()
    with history_manager.HISTORY_LOCK:
        save = threading.Thread(target=history_manager.log_completed_task, args=(_job("cut off"),), daemon=True)
        save.start()
        save.join(5)
        assert not save.is_alive()
    _restart(monkeypatch)
    assert _shown() == ["cut off", "old-0", "old-1", "old-2"]


def test_a_save_that_ends_during_the_stop_leaves_the_jobs_added_meanwhile(history, monkeypatch):
    """It looked at the disk before they came, so they aren't in what it writes."""
    persist = getattr(history_manager, "_persist_history_data")

    def _the_stop_comes_here(entries):
        stopping.REQUESTED.set()
        history_manager.log_completed_task(_job("cut off"))
        persist(entries)

    monkeypatch.setattr(history_manager, "_persist_history_data", _the_stop_comes_here)
    history_manager.log_completed_task(_job("finished"))
    assert _saved(history) == ["finished", "old-0", "old-1", "old-2"]
    monkeypatch.setattr(history_manager, "_persist_history_data", persist)
    _restart(monkeypatch)
    assert _shown() == ["cut off", "finished", "old-0", "old-1", "old-2"]


def test_a_stop_that_comes_while_the_file_is_deleted_loses_nothing(history, monkeypatch):
    """The job's line has to wait for the deletion. It went into the file that was just being deleted."""
    remove, saves = os.remove, []

    def _the_stop_comes_here(path):
        stopping.REQUESTED.set()
        saves.append(threading.Thread(target=history_manager.log_completed_task, args=(_job("cut off"),), daemon=True))
        saves[0].start()
        saves[0].join(0.3)
        remove(path)

    (history.parent / f"{history.name}.stopped").write_text(json.dumps(_job("earlier")) + "\n", encoding="utf-8")
    monkeypatch.setattr(stopped_jobs.os, "remove", _the_stop_comes_here)
    history_manager.log_completed_task(_job("finished"))
    saves[0].join(5)
    monkeypatch.setattr(stopped_jobs.os, "remove", remove)
    _restart(monkeypatch)
    assert _shown() == ["cut off", "finished", "earlier", "old-0", "old-1", "old-2"]


def test_the_first_job_ever_can_be_one_that_a_stop_cut_off(history, monkeypatch):
    """There's no history file then. The next start shows the job, and the next save makes the file, with both jobs."""
    history.unlink()
    stopping.REQUESTED.set()
    history_manager.log_completed_task(_job("cut off"))
    _restart(monkeypatch)
    assert _shown() == ["cut off"]
    history_manager.log_completed_task(_job("next"))
    assert _saved(history) == ["next", "cut off"]


def test_a_line_that_broke_off_costs_only_its_own_job(history, monkeypatch):
    """The process can end in the middle of a write."""
    stopping.REQUESTED.set()
    history_manager.log_completed_task(_job("whole"))
    with open(f"{history}.stopped", "ab") as file:
        file.write(b'{"task_id": "bro')
    _restart(monkeypatch)
    assert _shown() == ["whole", "old-0", "old-1", "old-2"]


def test_a_full_disk_that_cuts_a_line_off_costs_only_its_own_job(history, monkeypatch):
    """The next job isn't written to the end of that line."""
    stopping.REQUESTED.set()
    with open(f"{history}.stopped", "wb") as file:
        file.write(b'{"task_id": "bro')
    history_manager.log_completed_task(_job("whole"))
    _restart(monkeypatch)
    assert _shown() == ["whole", "old-0", "old-1", "old-2"]


@pytest.mark.parametrize("damage", [b"\xe9", b"\x01"], ids=["a broken byte", "a control byte"])
def test_a_damaged_byte_costs_no_job(history, monkeypatch, damage):
    """The server didn't show any job with it, at each start."""
    stopping.REQUESTED.set()
    history_manager.log_completed_task(_job("first"))
    history_manager.log_completed_task(_job("whole") | {"filename": "a film"})
    path = Path(f"{history}.stopped")
    path.write_bytes(path.read_bytes().replace(b"a film", b"a" + damage + b"film"))
    _restart(monkeypatch)
    assert _shown() == ["whole", "first", "old-0", "old-1", "old-2"]


def test_clearing_the_history_clears_these_jobs_too(history, monkeypatch):
    """Otherwise they'd be back with the next start."""
    stopping.REQUESTED.set()
    history_manager.log_completed_task(_job("cut off"))
    _restart(monkeypatch)
    history_manager.clear_history()
    assert [(file.name, file.read_text()) for file in history.parent.iterdir()] == [("task_history.json", "[]")]


@pytest.mark.parametrize("line", [b"null", b"17", b'"text"', b"[1, 2]", b"[]"])
def test_a_line_that_is_no_job_costs_only_itself(history, monkeypatch, line):
    """Valid JSON all the same. It's skipped, and the jobs before and after it are there."""
    stopping.REQUESTED.set()
    history_manager.log_completed_task(_job("first"))
    with open(f"{history}.stopped", "ab") as file:
        file.write(line + b"\n")
    history_manager.log_completed_task(_job("second"))
    _restart(monkeypatch)
    assert _shown() == ["second", "first", "old-0", "old-1", "old-2"]
    history_manager.log_completed_task(_job("next"))
    assert _saved(history) == ["next", "second", "first", "old-0", "old-1", "old-2"]
