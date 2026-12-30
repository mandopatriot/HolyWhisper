"""One entry that can't be written doesn't keep the jobs after it out of the history."""

import json

import pytest

from modules.monitoring import history_manager


@pytest.fixture(name="saved", autouse=True)
def fixture_saved():
    """The ids in the file on the disk."""
    history_manager.clear_history()
    yield lambda: [entry["task_id"] for entry in json.loads(open(history_manager.HISTORY_FILE, encoding="utf-8").read())]
    history_manager.clear_history()


def _job(task_id, **fields):
    history_manager.log_completed_task({"task_id": task_id, "type": "Transcription", "status": "completed", "result": {}, **fields})


def test_the_jobs_after_an_entry_that_cannot_be_written_are_saved(saved):
    """Only that entry is missing, in the memory and in the file."""
    _job("before")
    _job("odd", request_json={"initial_prompt": object()})
    _job("after")
    assert saved() == ["after", "before"]
    assert [entry["task_id"] for entry in history_manager.get_history()] == ["after", "before"]


@pytest.mark.parametrize("byte", [b"\xe9", b"\x01", b"\n"])
def test_a_broken_byte_costs_no_job(saved, byte):
    """Every save raised, or all the older jobs were gone, for one byte in a file name."""
    _job("old", filename="Amelie.mkv")
    _job("older", filename="Film.mkv")
    with open(history_manager.HISTORY_FILE, "rb") as file:
        damaged = file.read().replace(b"Amelie", b"Am" + byte + b"lie")
    with open(history_manager.HISTORY_FILE, "wb") as file:
        file.write(damaged)
    history_manager.HISTORY_CACHE.clear()  # the server's next start
    _job("new")
    assert saved() == ["new", "older", "old"]
    assert [entry["task_id"] for entry in history_manager.get_history()] == ["new", "older", "old"]


@pytest.mark.parametrize("junk", [b"{broken", b"\x00" * 4096, b"\xff\xfe["], ids=["no JSON", "zeros", "no text"])
def test_a_file_that_cannot_be_read_costs_only_what_was_in_it(saved, junk):
    """The jobs since the start are still in memory."""
    _job("before")
    with open(history_manager.HISTORY_FILE, "wb") as file:
        file.write(junk)
    _job("after")
    assert saved() == ["after", "before"]
