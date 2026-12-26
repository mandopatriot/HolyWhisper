"""UVR's merged stem and a full tmpfs: the room check, the wrapped ENOSPC retry, and a failure's open file.

On a 4 h 23 m film the merged 44.1 kHz vocals stem (about 2.8 GB) didn't fit the shipped 2G tmpfs.
audio-separator raised AudioExportError (a RuntimeError, the ENOSPC as its cause), so the retry on
disk never ran, and the job transcribed the mix. The half-written stem stayed open in the failure's
traceback frames and kept the tmpfs full after the job.
"""

import errno
import gc
import io
import os
from unittest import mock

import pytest

from modules.inference.pipeline import preprocessing
from modules.inference.pipeline.preprocessing import helpers, stems
from modules.inference.runtime import resumable_decode

CACHE = str(helpers.CACHE_DIR)


def _wrapped_no_space():
    """What audio-separator raises when the merged stem doesn't fit: AudioExportError from the ENOSPC."""
    try:
        try:
            raise OSError(errno.ENOSPC, "No space left on device")
        except OSError as cause:
            raise RuntimeError("Failed to publish audio output with pydub: [Errno 28] No space left on device") from cause
    except RuntimeError as err:
        err.path = f"{CACHE}/in_(Vocals).wav"
        return err


@pytest.mark.parametrize(("fits", "expected"), [(True, [CACHE, "/disk"]), (False, ["/disk"])])
def test_the_tmpfs_cache_is_skipped_when_the_stem_would_not_fit(tmp_path, fits, expected):
    """The check uses resolve_temp_dir with the input's size, the same 1.5x headroom rule as get_temp_dir."""
    audio = tmp_path / "in.wav"
    audio.write_bytes(b"\0" * 1000)
    chosen = os.path.abspath(CACHE) if fits else "/disk"
    with mock.patch.object(helpers.config, "resolve_temp_dir", return_value=chosen) as resolve:
        assert helpers.__dict__["_with_room"]([CACHE, "/disk"], str(audio)) == expected
    assert resolve.call_args.args[0] == CACHE
    assert resolve.call_args.args[3] == 1000


def test_with_only_the_cache_and_no_room_nothing_is_left(tmp_path):
    """No folder with room: no candidates, so separate_with_fallback ends with its "No space left on any candidate"."""
    with mock.patch.object(helpers.config, "resolve_temp_dir", return_value="/disk"):
        assert not helpers.__dict__["_with_room"]([CACHE], str(tmp_path / "missing.wav"))


def test_a_separator_writing_to_the_cache_is_rebuilt_for_the_disk_folder():
    """The first candidate can now be the disk folder, so a separator still pointed at the cache is rebuilt."""
    sep = mock.MagicMock(output_dir=CACHE)
    rebuilt = mock.MagicMock()
    factory = mock.MagicMock(return_value=rebuilt)
    assert helpers.__dict__["_maybe_recreate_separator"](sep, factory, "/disk", 0) is rebuilt
    factory.assert_called_once_with("/disk")
    assert helpers.__dict__["_maybe_recreate_separator"](sep, factory, CACHE, 0) is sep


def test_a_wrapped_enospc_retries_on_the_next_folder():
    """AudioExportError's ENOSPC cause counts as out of space: the next folder is tried."""
    sep = mock.MagicMock(output_dir=CACHE)
    sep.separate.side_effect = _wrapped_no_space()
    fallback = mock.MagicMock()
    fallback.separate.return_value = ["/disk/vocals.wav"]
    factory = mock.MagicMock(return_value=fallback)
    with (
        mock.patch("os.makedirs"),
        mock.patch.object(helpers, "_with_room", side_effect=lambda dirs, _path: dirs),
        mock.patch.object(helpers, "_initialize_chunk_tracking_context"),
        mock.patch.object(helpers, "_ensure_separator_permanent_patch"),
    ):
        result, used = helpers.separate_with_fallback(sep, factory, "in.wav", hooks={"candidate_dirs_fn": lambda: [CACHE, "/disk"]})
    assert result == ["/disk/vocals.wav"]
    assert used is fallback


def test_another_runtime_error_still_propagates():
    """A RuntimeError with no ENOSPC behind it isn't retried."""
    sep = mock.MagicMock(output_dir=CACHE)
    sep.separate.side_effect = RuntimeError("model failed")
    with (
        mock.patch("os.makedirs"),
        mock.patch.object(helpers, "_with_room", side_effect=lambda dirs, _path: dirs),
        mock.patch.object(helpers, "_initialize_chunk_tracking_context"),
        mock.patch.object(helpers, "_ensure_separator_permanent_patch"),
        pytest.raises(RuntimeError, match="model failed"),
    ):
        helpers.separate_with_fallback(sep, mock.MagicMock(), "in.wav", hooks={"candidate_dirs_fn": lambda: [CACHE, "/disk"]})


def _open_paths():
    return {os.readlink(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd") if os.path.exists(f"/proc/self/fd/{fd}")}


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_releasing_the_frames_closes_a_file_the_failure_left_open(tmp_path):
    """Like pydub's export on ENOSPC: the file opened inside the failing call stays open from the
    traceback, and a reference cycle keeps it so only a gc pass would free it. Clearing the frames
    closes it now."""
    target = tmp_path / "stem.wav"

    def _export():
        handle = io.FileIO(target, "wb")
        handle.write(b"x")
        raise OSError(errno.ENOSPC, "No space left on device")

    def _publish():
        error = None
        try:
            _export()
        except OSError as exc:
            error = exc  # the cycle audio_io.atomic_output_path makes
        raise RuntimeError("Failed to publish audio output") from error

    gc.disable()
    try:
        with pytest.raises(RuntimeError) as failure:
            _publish()
        assert str(target) in _open_paths()
        helpers.release_frames(failure.value)
        assert str(target) not in _open_paths()
    finally:
        gc.enable()


def test_a_failed_separation_marks_the_skip_and_releases_its_frames(caplog):
    """The final failure path logs the error with its traceback, says the job runs unseparated, and releases the frames."""
    manager = mock.MagicMock(_device_id="CPU")
    manager._should_cpu_fallback.return_value = False
    error = RuntimeError("model failed")
    with mock.patch.object(stems, "give_up", wraps=stems.give_up) as give_up, caplog.at_level("ERROR"):
        result = preprocessing.PreprocessingManager._handle_preprocess_error(manager, "/tmp/whisper/in.wav", None, error)
    assert result == "/tmp/whisper/in.wav"
    give_up.assert_called_once_with("/tmp/whisper/in.wav", error, "[UVR] Processing failed on CPU")
    assert stems.take_isolation_skip() == "separation failed (RuntimeError)"
    (record,) = [r for r in caplog.records if r.levelname == "ERROR"]
    assert record.getMessage().startswith("[UVR] Processing failed on CPU: model failed")
    assert record.exc_info and record.exc_info[1] is error


def test_the_job_logs_that_it_runs_unseparated(caplog):
    """_record_skip adds a job-tagged WARNING next to the task's isolation=skipped."""
    with (
        mock.patch.object(stems, "take_isolation_skip", return_value="separation failed (RuntimeError)"),
        mock.patch.object(resumable_decode.scheduler, "update_task_metadata") as update,
        caplog.at_level("WARNING"),
    ):
        assert resumable_decode.__dict__["_record_skip"]("/in.wav", stems.FILM_STAGE) == "/in.wav"
    update.assert_called_once_with(isolation="skipped", isolation_skip_reason="separation failed (RuntimeError)")
    assert "runs on the unseparated audio" in caplog.text


def test_a_language_check_without_isolation_says_nothing_about_the_film(caplog):
    """Its short clip has the log line, and the film's own isolation is still to come."""
    with (
        mock.patch.object(stems, "take_isolation_skip", return_value="separation failed (RuntimeError)"),
        mock.patch.object(resumable_decode.scheduler, "update_task_metadata") as update,
        caplog.at_level("WARNING"),
    ):
        assert resumable_decode.__dict__["_record_skip"]("/clip.wav", "Vocal Isolation") == "/clip.wav"
    update.assert_not_called()
    assert "isolation was skipped (separation failed (RuntimeError))" in caplog.text
