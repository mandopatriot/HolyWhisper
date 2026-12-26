"""Standardization out of space on the temp folder converts once more on disk (utils._convert_base)."""

import errno
import inspect
import os
import shutil
from unittest import mock

import pytest

from modules.core import utils, utils_helpers

_convert_base = utils.__dict__["_convert_base"]
_out_of_space = utils.__dict__["_out_of_space"]


def _no_space():
    """The RuntimeError an FFmpeg run that ran out of space becomes (utils_helpers marks it)."""
    return RuntimeError("FFmpeg failed with return code 228 (No space left)")


def _patched(tmp_path, errors, disk=None):
    """FFmpeg failing with ``errors`` in turn, the temp folder at tmp_path/ram and the job's disk folder at ``disk``."""
    (tmp_path / "ram").mkdir(exist_ok=True)
    return (
        mock.patch("modules.core.utils._run_ffmpeg_standardization", side_effect=errors),
        mock.patch("modules.core.utils.get_audio_duration", return_value=5.0),
        mock.patch("modules.core.utils.config.get_temp_dir", return_value=str(tmp_path / "ram")),
        mock.patch("modules.core.utils.job_temp.choose", return_value=str(disk or tmp_path / "ram")),
    )


def _source(tmp_path):
    source = tmp_path / "in.mkv"
    source.write_bytes(b"media")
    return str(source)


def test_a_conversion_out_of_space_runs_once_more_on_disk(tmp_path, caplog):
    """ENOSPC on the temp folder: one more conversion in the job's persistent folder, logged as
    the disk fallback, instead of a 400 that calls the media invalid."""
    disk = tmp_path / "disk"
    disk.mkdir()
    ffmpeg, duration, temp_dir, choose = _patched(tmp_path, [_no_space(), None], disk)
    with duration, temp_dir, choose, caplog.at_level("WARNING", logger="modules.core.utils"), ffmpeg as run:
        result = _convert_base(_source(tmp_path), utils.STANDARD_AUDIO_FLAGS, 16000, 1)
    assert run.call_count == 2
    assert os.path.dirname(result) == str(disk)
    assert "disk fallback" in caplog.text
    assert not [record for record in caplog.records if record.levelname == "ERROR"], "a conversion that worked is no error"
    assert not getattr(utils.THREAD_CONTEXT, "convert_on_disk", False)


@pytest.mark.parametrize("errors, given", [([RuntimeError("FFmpeg failed: code 1")], None), ([_no_space(), _no_space()], "full")])
def test_other_failures_or_a_full_disk_are_not_retried(tmp_path, caplog, errors, given):
    """Only out of space on the temp folder retries, and only once: a bad file ends the conversion, and a disk that is
    full too is told to the caller, as the file is fine."""
    ffmpeg, duration, temp_dir, choose = _patched(tmp_path, errors)
    with duration, temp_dir, choose, ffmpeg as run:
        try:
            assert _convert_base(_source(tmp_path), utils.STANDARD_AUDIO_FLAGS, 16000, 1) is given
        except utils_helpers.NoTempSpaceError:
            assert given == "full"
    assert run.call_count == len(errors)
    assert [record.levelname for record in caplog.records if "standardization failed" in record.getMessage()][-1] == "ERROR"
    assert not getattr(utils.THREAD_CONTEXT, "convert_on_disk", False)


def test_the_retry_forwards_every_option(tmp_path):
    """The retry is the same conversion on disk: every parameter of _convert_base reaches it
    unchanged, so one added later fails here until the retry passes it on."""
    params = inspect.signature(_convert_base).parameters
    options = {name: f"<{name}>" for name, param in params.items() if param.default is not inspect.Parameter.empty}
    options.update(tag="Prep", yield_cb=lambda: None, input_flags=["-f", "s16le"], normalization_filters=["anull"])
    calls = []

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))
        return _convert_base(*args, **kwargs)

    ffmpeg, duration, temp_dir, choose = _patched(tmp_path, [_no_space(), None])
    with ffmpeg, duration, temp_dir, choose, mock.patch("modules.core.utils._convert_base", side_effect=_spy):
        _convert_base(_source(tmp_path), utils.STANDARD_AUDIO_FLAGS, 16000, 1, **options)
    assert len(calls) == 1
    args, kwargs = calls[0]
    received = dict(zip(params, args)) | kwargs
    assert {name: received.get(name) for name in options} == options


def test_the_out_of_space_check():
    """A full disk or quota as an OSError, or in FFmpeg's stderr; nothing else."""
    assert _out_of_space(OSError(errno.EDQUOT, "Disk quota exceeded"))
    assert _out_of_space(OSError(errno.ENOSPC, "No space left on device"))
    assert _out_of_space(_no_space())
    assert not _out_of_space(RuntimeError("FFmpeg failed with return code 1"))


def test_the_flag_is_restored_when_the_retry_raises(tmp_path):
    """The retry restores the flag's earlier value even when it raises, so a nested call can't clear an outer one."""
    setattr(utils.THREAD_CONTEXT, "convert_on_disk", None)
    ffmpeg, _, temp_dir, choose = _patched(tmp_path, [_no_space()])
    probe = mock.patch("modules.core.utils.get_audio_duration", side_effect=[5.0, RuntimeError("probe failed")])
    with ffmpeg, probe, temp_dir, choose, pytest.raises(RuntimeError, match="probe failed"):
        _convert_base(_source(tmp_path), utils.STANDARD_AUDIO_FLAGS, 16000, 1)
    assert getattr(utils.THREAD_CONTEXT, "convert_on_disk", "unset") is None
    delattr(utils.THREAD_CONTEXT, "convert_on_disk")


@pytest.mark.skipif(not shutil.which("ffmpeg") or not os.path.exists("/dev/full"), reason="needs ffmpeg and /dev/full")
def test_real_ffmpeg_out_of_space_is_recognised(caplog):
    """Real FFmpeg writing to /dev/full (every write is ENOSPC): run_stream's error carries no
    stderr, so the streamed output must mark it, or the disk fallback would never trigger."""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono"]
    command += ["-t", "5", "-f", "wav", "-y", "/dev/full"]
    with pytest.raises(RuntimeError) as failure:
        utils_helpers.__dict__["_execute_ffmpeg_with_watchdog"](command, 5.0, 60, utils.format_duration)
    assert _out_of_space(failure.value)
    assert [record.levelname for record in caplog.records if "failed execution" in record.getMessage()] == ["WARNING"]


def test_a_plain_ffmpeg_failure_is_not_out_of_space(tmp_path, caplog):
    """A real failure for another reason (no such input) isn't taken for ENOSPC."""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(tmp_path / "missing.wav"), "-f", "wav", "-y"]
    command.append(str(tmp_path / "out.wav"))
    with pytest.raises(RuntimeError) as failure:
        utils_helpers.__dict__["_execute_ffmpeg_with_watchdog"](command, 5.0, 60, utils.format_duration)
    assert not _out_of_space(failure.value)
    assert [record.levelname for record in caplog.records if "failed execution" in record.getMessage()] == ["ERROR"]
