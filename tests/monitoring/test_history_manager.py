"""Tests for modules/monitoring/history_manager.py."""

import datetime
import errno
import json
import os
import threading
import time
from unittest import mock

import pytest

from modules.monitoring import history_helpers, history_manager, io_utils

# Every test here mutates history_manager's module-level caches and writes files.
pytestmark = pytest.mark.usefixtures("reset_history_cache")


def test_log_completed_task_transcription():
    """Test logging a transcription task to history."""
    task_data = {
        "task_id": "123",
        "type": "Transcription",
        "video_duration": 120,
        "start_time": time.time() - 10,
        "result": {"segments": [{"start": 0, "end": 10, "text": "Hello"}, {"start": 10, "end": 20, "text": "World"}]},
    }
    history_manager.log_completed_task(task_data)

    task_history = history_manager.get_history()
    assert len(task_history) == 1
    assert (
        task_history[0]["task_id"],
        task_history[0]["segments_processed"],
        "completed_at" in task_history[0],
    ) == ("123", 2, True)


def test_log_completed_task_language_detection():
    """Test logging a language-detection task to history."""
    ld_data = {
        "task_id": "456",
        "type": "Language Detection",
        "start_time": time.time() - 2,
        "result": {"segments_processed": 5},
    }
    history_manager.log_completed_task(ld_data)
    task_history = history_manager.get_history()
    assert task_history[0]["task_id"] == "456"
    assert task_history[0]["segments_processed"] == 5


def test_history_stats():
    """Test history stats calculation."""
    # Log tasks with different types/endpoints
    history_manager.log_completed_task({"task_id": "1", "video_duration": 60.0, "endpoint": "/asr"})
    history_manager.log_completed_task({"task_id": "2", "video_duration": 40.0, "endpoint": "/detect-language"})
    history_manager.log_completed_task({"task_id": "3", "video_duration": 50.0, "endpoint": "/v1/audio/transcriptions"})

    _history, stats = history_manager.get_history_stats()
    assert stats == {
        "all_time": 150.0,
        "today": 150.0,
        "this_month": 150.0,
        "this_year": 150.0,
        "count_all_time": 3,
        "count_today": 3,
        "asr": {"count": 2, "duration": 110.0},
        "detectlang": {"count": 1, "duration": 40.0},
        "audio": {"count": 0, "duration": 0.0},
    }


def test_history_persistence(monkeypatch):
    """Test that history is saved to SSD and reloaded."""
    history_manager.log_completed_task({"task_id": "p1", "video_duration": 50})

    # Force reload by clearing cache
    monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
    monkeypatch.setattr(history_manager, "STATS_CACHE", None)

    task_history = history_manager.get_history()
    assert len(task_history) == 1
    assert task_history[0]["task_id"] == "p1"


def test_history_limit():
    """Test that history is limited to MAX_HISTORY_DISK."""
    with (
        mock.patch("modules.monitoring.history_manager.MAX_HISTORY_DISK", 2),
        mock.patch("modules.monitoring.history_manager.MAX_HISTORY_RAM", 2),
    ):
        history_manager.log_completed_task({"task_id": "1"})
        history_manager.log_completed_task({"task_id": "2"})
        history_manager.log_completed_task({"task_id": "3"})

        task_history = history_manager.get_history()
        assert len(task_history) == 2
        assert task_history[0]["task_id"] == "3"


def test_ensure_loaded_corrupt(reset_history_cache, monkeypatch):
    """Test resilience to corrupt JSON on SSD."""
    with open(reset_history_cache, "w", encoding="utf-8") as f:
        f.write("corrupt")

    monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
    history_manager.ensure_loaded()
    assert not history_manager.HISTORY_CACHE


def test_history_manager_exceptions():
    """Cover exception handling in log_completed_task."""
    # Passing None to a dict operation should trigger TypeError
    history_manager.log_completed_task(None)


def test_history_manager_stats_cache(monkeypatch):
    """Cover stats cache hit branch."""
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    monkeypatch.setattr(history_manager, "STATS_CACHE", {"cached": True})
    monkeypatch.setattr(history_manager, "STATS_CACHE_DATE", today_str)
    _history, stats = history_manager.get_history_stats()
    assert stats["cached"] is True


def test_load_history_cache_from_disk_prefers_primary_entries() -> None:
    """Primary history entries should take precedence over any legacy source."""
    primary_entries = [{"task_id": "primary-1"}]
    with (
        mock.patch("modules.monitoring.history_manager._load_primary_history_entries", return_value=primary_entries),
        mock.patch("modules.monitoring.history_manager._load_legacy_history_entries") as legacy_loader,
    ):
        entries, imported_from_legacy = history_manager._load_history_cache_from_disk()

    assert entries == primary_entries
    assert imported_from_legacy is False
    legacy_loader.assert_not_called()


def test_load_history_cache_from_disk_returns_empty_without_legacy_candidates() -> None:
    """Missing primary and missing legacy data should return empty history without legacy-import flag."""
    with (
        mock.patch("modules.monitoring.history_manager._load_primary_history_entries", return_value=None),
        mock.patch("modules.monitoring.history_manager._load_legacy_history_entries", return_value=None),
    ):
        entries, imported_from_legacy = history_manager._load_history_cache_from_disk()

    assert entries == []
    assert imported_from_legacy is False


def test_a_clearing_that_fails_clears_nothing(tmp_path, monkeypatch):
    """Neither the memory nor the file, and whoever asked hears of it."""
    monkeypatch.setattr(history_manager, "HISTORY_FILE", str(tmp_path / "history.json"))
    history_manager.log_completed_task({"task_id": "kept", "status": "completed"})
    with mock.patch("modules.monitoring.history_helpers.open", create=True, side_effect=PermissionError("read-only")):
        with pytest.raises(PermissionError):
            history_manager.clear_history()
    assert [task["task_id"] for task in history_manager.get_history()] == ["kept"]
    history_manager.clear_history()
    assert (history_manager.get_history(), (tmp_path / "history.json").read_text()) == ([], "[]")


def test_history_stats_persistent_on_clear():
    """Test that analytics stats are preserved when history is cleared."""
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    task_data = {"task_id": "1", "video_duration": 60.0, "completed_at": f"{today_str} 12:00:00"}
    history_manager.log_completed_task(task_data)

    # Verify history is saved and stats calculate correctly
    task_history = history_manager.get_history()
    assert len(task_history) == 1
    _, stats = history_manager.get_history_stats()

    # Clear history
    history_manager.clear_history()

    # History list should be empty
    assert len(history_manager.get_history()) == 0

    # Stats should still be present!
    _, stats_after_clear = history_manager.get_history_stats()
    assert (stats["count_all_time"], stats["all_time"], stats_after_clear) == (
        1,
        60.0,
        {
            "all_time": 60.0,
            "today": 60.0,
            "this_month": 60.0,
            "this_year": 60.0,
            "count_all_time": 1,
            "count_today": 1,
            "asr": {"count": 1, "duration": 60.0},
            "detectlang": {"count": 0, "duration": 0.0},
            "audio": {"count": 0, "duration": 0.0},
        },
    )


def test_ensure_loaded_backfills_filenames(tmp_path, monkeypatch):
    """Verify ensure_loaded correctly cleans and backfills generic filenames from request_json."""
    history_file = tmp_path / "task_history.json"
    dummy_history = [
        {"task_id": "1", "filename": "audio_file", "request_json": {"video_file": "/movies/my_awesome_video.mp4"}},
        {"task_id": "2", "filename": "Unknown Media", "request_json": {"local_path": "/audio/podcast.wav"}},
        {
            "task_id": "3",
            "filename": "already_correct.mp3",
            "request_json": {"video_file": "should_not_overwrite_this.mp4"},
        },
    ]
    history_file.write_text(json.dumps(dummy_history), encoding="utf-8")

    with mock.patch("modules.monitoring.history_manager.HISTORY_FILE", str(history_file)):
        monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
        history_manager.ensure_loaded()

        cache = history_manager.HISTORY_CACHE
        assert len(cache) == 3
        # Check backfilled fields
        assert cache[0]["filename"] == "my_awesome_video.mp4"
        assert cache[1]["filename"] == "podcast.wav"
        assert cache[2]["filename"] == "already_correct.mp3"


def test_log_completed_task_backfills_generic_filename(tmp_path, monkeypatch):
    """History writes should recover Bazarr-style filenames from request_json.local_path."""
    history_file = tmp_path / "task_history.json"
    task_data = {
        "task_id": "bazarr-1",
        "filename": "",
        "request_json": {
            "local_path": "/tv/The Show - Long Name/Season 3/The Show (IT) - S03E01 - Some Title WEBDL-1080p.mkv",
            "audio_file": "",
        },
        "status": "completed",
        "logs": ["19:00:01 sample log"],
    }

    with mock.patch("modules.monitoring.history_manager.HISTORY_FILE", str(history_file)):
        monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
        history_manager.log_completed_task(task_data)

        assert history_manager.HISTORY_CACHE[0]["filename"] == "The Show (IT) - S03E01 - Some Title WEBDL-1080p.mkv"


def test_get_history_backfills_filename_from_bazarr_json_path_key(tmp_path, monkeypatch):
    """Legacy history entries may store the media path as request_json object key."""
    history_file = tmp_path / "task_history.json"
    path = "/tv/The Show - Long Name/Season 3/The Show (IT) - S03E01 - Some Title WEBDL-1080p.mkv"
    history_file.write_text(
        json.dumps(
            [
                {
                    "task_id": "bazarr-key-1",
                    "filename": "Unknown Media",
                    "request_json": {path: ""},
                    "status": "failed",
                }
            ]
        ),
        encoding="utf-8",
    )

    with mock.patch("modules.monitoring.history_manager.HISTORY_FILE", str(history_file)):
        monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
        history = history_manager.get_history()

    assert history[0]["filename"] == "The Show (IT) - S03E01 - Some Title WEBDL-1080p.mkv"


def test_get_history_backfills_request_json_from_bazarr_path_key(tmp_path, monkeypatch):
    """Serving history should normalize Bazarr path-as-key request payloads."""
    history_file = tmp_path / "task_history.json"
    path = "/tv/The Show - Long Name/Season 3/The Show (IT) - S03E01 - Some Title WEBDL-1080p.mkv"
    history_file.write_text(
        json.dumps(
            [
                {
                    "task_id": "bazarr-key-req-1",
                    "filename": "Unknown Media",
                    "request_json": {path: ""},
                    "status": "failed",
                }
            ]
        ),
        encoding="utf-8",
    )

    with mock.patch("modules.monitoring.history_manager.HISTORY_FILE", str(history_file)):
        monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
        history = history_manager.get_history()

    assert history[0]["request_json"] == {"local_path": path}


def test_get_history_backfills_generic_filename_without_reload(tmp_path, monkeypatch):
    """Serving history should repair generic filenames already present in RAM cache."""
    history_file = tmp_path / "task_history.json"
    monkeypatch.setattr(
        history_manager,
        "HISTORY_CACHE",
        [
            {
                "task_id": "live-1",
                "filename": "Unknown Media",
                "request_json": {"local_path": "/media/show/episode.mkv"},
            }
        ],
    )

    with mock.patch("modules.monitoring.history_manager.HISTORY_FILE", str(history_file)):
        history = history_manager.get_history()

    assert history[0]["filename"] == "episode.mkv"


def test_ensure_loaded_imports_legacy_history_when_primary_missing(tmp_path, monkeypatch):
    """Upgrade path should import history from legacy data location when new state file is absent."""
    new_history_file = tmp_path / "state" / "task_history.json"
    legacy_history_file = tmp_path / "legacy" / "task_history.json"
    legacy_history_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_history_file.write_text(
        json.dumps(
            [
                {
                    "task_id": "legacy-1",
                    "filename": "audio_file",
                    "request_json": {"local_path": "/media/legacy_movie.mkv"},
                    "status": "completed",
                }
            ]
        ),
        encoding="utf-8",
    )

    with (
        mock.patch("modules.monitoring.history_manager.HISTORY_FILE", str(new_history_file)),
        mock.patch("modules.monitoring.history_manager.LEGACY_HISTORY_FILES", [str(legacy_history_file)]),
    ):
        monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
        history_manager.ensure_loaded()

        cache = history_manager.HISTORY_CACHE
        assert len(cache) == 1
        assert cache[0]["task_id"] == "legacy-1"
        assert cache[0]["filename"] == "legacy_movie.mkv"
        assert new_history_file.exists()


class TestTruncateLargeSegments:
    """History truncation must not reach back into the caller's response.

    ``task_data["result"]`` is the same object the request handler returns to the client,
    and ``log_completed_task`` only shallow-copies ``task_data`` afterwards. Truncating in
    place therefore clipped real transcripts on the way out. Measured on a 20-minute clip:
    169 segments reaching 1202s were delivered as 100 segments ending at 765s.
    """

    def _result(self, n_segments):
        return {
            "segments": [{"start": float(i), "end": float(i) + 1.0, "text": f"seg {i}"} for i in range(n_segments)],
            "language": "es",
        }

    def test_callers_segments_are_not_truncated(self):
        result = self._result(169)
        task_data = {"result": result}

        history_helpers.truncate_large_segments(task_data)

        assert len(result["segments"]) == 169
        assert result["segments"][-1]["end"] == 169.0
        assert "segments_truncated" not in result

    def test_history_copy_is_truncated(self):
        task_data = {"result": self._result(169)}

        history_helpers.truncate_large_segments(task_data)

        stored = task_data["result"]
        assert len(stored["segments"]) == 100
        assert stored["segments_total_count"] == 169
        assert stored["segments_truncated"] is True

    def test_other_result_fields_survive_truncation(self):
        task_data = {"result": self._result(169)}

        history_helpers.truncate_large_segments(task_data)

        assert task_data["result"]["language"] == "es"

    def test_result_at_or_below_limit_is_left_alone(self):
        result = self._result(100)
        task_data = {"result": result}

        history_helpers.truncate_large_segments(task_data)

        assert task_data["result"] is result
        assert "segments_truncated" not in result

    def test_missing_result_is_a_noop(self):
        task_data = {}
        history_helpers.truncate_large_segments(task_data)
        assert task_data == {}

    def test_empty_segments_is_a_noop(self):
        task_data = {"result": {"segments": []}}
        history_helpers.truncate_large_segments(task_data)
        assert task_data["result"]["segments"] == []


class TestHistoryEntryTruncationIsolation:
    """The history file gets the small copy; the caller keeps the whole transcript.

    This is the regression behind the long-recorded long-form "coverage" defect. Keeping the
    *history file* small clipped the very dict the request handler returns, so every response
    over 100 segments reached the client truncated -- 169 segments ending at 1202s delivered
    as 100 ending at 765s. Both halves are asserted here, because fixing one without the
    other is exactly how this was wrong twice.
    """

    @staticmethod
    def _task_with_segments(count: int) -> dict:
        return {
            "task_id": "truncation-regression",
            "type": "Transcription",
            "endpoint": "/asr",
            "video_duration": 1203.0,
            "result": {
                "text": "full transcript",
                "segments": [{"start": float(i), "end": float(i) + 1.0, "text": f"segment {i}"} for i in range(count)],
            },
        }

    def test_the_callers_task_data_keeps_every_segment(self):
        task_data = self._task_with_segments(169)

        history_manager.log_completed_task(task_data)

        assert len(task_data["result"]["segments"]) == 169
        assert task_data["result"]["segments"][-1]["text"] == "segment 168"
        # The caller's copy is the response; it must carry no truncation markers at all.
        assert "segments_truncated" not in task_data["result"]
        assert "segments_total_count" not in task_data["result"]

    def test_the_inserted_history_entry_is_clipped_and_says_so(self):
        history_manager.log_completed_task(self._task_with_segments(169))

        entry = history_manager.HISTORY_CACHE[0]
        assert len(entry["result"]["segments"]) == 100
        assert entry["result"]["segments_total_count"] == 169
        assert entry["result"]["segments_truncated"] is True

    def test_a_transcript_within_the_cap_is_stored_whole_and_unmarked(self):
        """The boundary matters: a 100-segment result must not be labelled truncated."""
        history_manager.log_completed_task(self._task_with_segments(100))

        entry = history_manager.HISTORY_CACHE[0]
        assert len(entry["result"]["segments"]) == 100
        assert "segments_truncated" not in entry["result"]


@pytest.mark.parametrize("broken", [b"", b'[{"task_id": "old"}, {"task', b"\x00" * 4096, b'{"no": "list"}'])
def test_a_history_that_cant_be_read_is_kept_aside(reset_history_cache, broken):
    """After a power cut the file can be empty or cut. The next job doesn't write over it."""
    reset_history_cache.write_bytes(broken)
    history_manager.log_completed_task({"task_id": "new"})
    history_manager.flush_history()
    assert reset_history_cache.with_name("task_history.json.bad").read_bytes() == broken
    assert [job["task_id"] for job in json.loads(reset_history_cache.read_text())] == ["new"]


def test_a_disk_that_doesnt_answer_costs_no_history(reset_history_cache):
    """The file may well be good. It stays, nothing is written over it, and the next save has both jobs."""
    reset_history_cache.write_text('[{"task_id": "old"}]')
    with mock.patch("modules.monitoring.io_utils.open", create=True, side_effect=OSError(5, "Input/output error")):
        assert history_manager.get_history() == []
        history_manager.log_completed_task({"task_id": "new"})
        history_manager.flush_history()
    assert json.loads(reset_history_cache.read_text()) == [{"task_id": "old"}]
    history_manager.flush_history()
    assert [job["task_id"] for job in json.loads(reset_history_cache.read_text())] == ["new", "old"]
    assert not list(reset_history_cache.parent.glob("*.bad"))


@pytest.mark.parametrize("write", [lambda path: io_utils.write_json_file(path, [1]), lambda path: _save_statistics(path)])
def test_the_bytes_are_on_the_disk_before_the_file_gets_its_name(tmp_path, write):
    """Else a power cut can leave an empty file under the right name."""
    steps, real = [], os.replace
    with (
        mock.patch.object(io_utils.os, "fsync", side_effect=lambda file: steps.append(os.fstat(file).st_size)),
        mock.patch.object(io_utils.os, "replace", side_effect=lambda *names: steps.append("named") or real(*names)),
    ):
        write(str(tmp_path / "a.json"))
    assert steps == [(tmp_path / "a.json").stat().st_size, "named"] and steps[0]


def _save_statistics(path):
    with mock.patch.object(history_manager, "ANALYTICS_FILE", path):
        getattr(history_manager, "_persist_analytics_cache")({"2026-01-01": {"asr": 1}})


def _fails(times):
    """An open that fails that often with a disk error, then works."""
    left = [OSError(5, "Input/output error")] * times

    def _open(*args, **kwargs):
        if left:
            raise left.pop()
        return open(*args, **kwargs)

    return mock.patch("modules.monitoring.io_utils.open", _open, create=True)


def test_one_failed_read_leaves_a_good_history_alone(reset_history_cache):
    """The next look at the page has it."""
    reset_history_cache.write_text('[{"task_id": "old"}]')
    with _fails(1):
        assert (history_manager.get_history(), [job["task_id"] for job in history_manager.get_history()]) == ([], ["old"])
    assert not list(reset_history_cache.parent.glob("*.bad"))


def test_the_page_gets_the_old_jobs_back_with_the_next_save(reset_history_cache):
    """A job ended while the disk didn't answer, so the list isn't empty and the page doesn't read the file any more."""
    reset_history_cache.write_text('[{"task_id": "old"}]')
    with _fails(9):
        history_manager.log_completed_task({"task_id": "new"})
        assert [job["task_id"] for job in history_manager.get_history()] == ["new"]
    history_manager.log_completed_task({"task_id": "newer"})
    assert [job["task_id"] for job in history_manager.get_history()] == ["newer", "new", "old"]


def test_an_unreadable_history_is_in_the_log_once(reset_history_cache, caplog):
    """The page asks every two seconds. After a good read the next trouble is news again."""
    reset_history_cache.write_text('[{"task_id": "old"}]')
    for expected in (1, 2):
        with _fails(9):
            for _ in range(9):
                history_manager.ensure_loaded()
        assert len([line for line in caplog.messages if "can't be used now" in line]) == expected
        history_manager.ensure_loaded()
        history_manager.HISTORY_CACHE = []


def test_a_broken_history_brings_no_older_release_back(reset_history_cache, tmp_path, caplog):
    """Jobs that somebody cleared long ago came back with it."""
    (tmp_path / "legacy.json").write_text('[{"task_id": "cleared"}]')
    reset_history_cache.write_text("[{")
    with mock.patch.object(history_manager, "LEGACY_HISTORY_FILES", [str(tmp_path / "legacy.json")]):
        assert history_manager.get_history() == history_manager.get_history() == []
    assert len([line for line in caplog.messages if "couldn't be read" in line]) == 1


def test_a_page_that_loads_waits_for_a_save(reset_history_cache):
    """Else it renames the file that was saved just now, for the broken one it found before."""
    reset_history_cache.write_text("[{")
    with history_manager.HISTORY_LOCK:
        page = threading.Thread(target=history_manager.ensure_loaded)
        page.start()
        page.join(0.2)
        assert page.is_alive() and reset_history_cache.exists()
        history_manager.HISTORY_CACHE = [{"task_id": "new"}]
    page.join(10)
    assert reset_history_cache.exists() and history_manager.HISTORY_CACHE == [{"task_id": "new"}]


@pytest.mark.parametrize("broken", ['{"2026-01-01": {"asr"', "[]"])
def test_broken_statistics_are_kept_aside(reset_history_cache, broken):
    """They go back further than the history, so it can't bring them back."""
    statistics = reset_history_cache.with_name("analytics_stats.json")
    statistics.write_text(broken)
    history_manager.ensure_analytics_loaded()
    assert statistics.with_name("analytics_stats.json.bad").read_text() == broken and statistics.exists()


def test_a_job_counts_once_when_the_statistics_were_broken(reset_history_cache):
    """It ended before anybody looked at the page. The recount from the history had it, and then it was added again."""
    reset_history_cache.with_name("analytics_stats.json").write_text("{")
    history_manager.log_completed_task({"task_id": "1", "status": "completed", "endpoint": "/asr", "video_duration": 60.0})
    assert history_manager.get_history_stats()[1]["all_time"] == 60.0


def test_a_share_without_fsync_still_keeps_the_history(reset_history_cache):
    """Some shares answer that they can't do that. A full disk is another matter: there the old file stays."""
    with mock.patch.object(io_utils.os, "fsync", side_effect=OSError(errno.EINVAL, "Invalid argument")):
        history_manager.log_completed_task({"task_id": "1"})
    assert [job["task_id"] for job in json.loads(reset_history_cache.read_text())] == ["1"]
    with mock.patch.object(io_utils.os, "fsync", side_effect=OSError(errno.ENOSPC, "No space left on device")):
        history_manager.log_completed_task({"task_id": "2"})
    assert [job["task_id"] for job in json.loads(reset_history_cache.read_text())] == ["1"]
