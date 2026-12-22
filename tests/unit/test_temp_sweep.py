"""temp_sweep: leftover tmp*.wav files are removed at startup, recent ones and other files kept."""

import asyncio
import contextvars
import inspect
import logging
import os
import time
from types import SimpleNamespace

import pytest

from modules.core import model_provisioning, temp_sweep, utils, utils_helpers
from modules.inference import scheduler


def _file(path, size, age_sec, now):
    """Write ``size`` bytes to ``path`` and date it ``age_sec`` before ``now``."""
    path.write_bytes(b"\0" * size)
    os.utime(path, (now - age_sec, now - age_sec))
    return path


def test_old_temp_wavs_go_and_recent_or_other_files_stay(tmp_path, caplog):
    """Only the app's temp names older than 6 h go; other names and recent files stay."""
    now = 1_800_000_000.0
    old = _file(tmp_path / "tmpabc12345.wav", 1000, 7 * 3600, now)
    recent = _file(tmp_path / "tmpdef45678.wav", 1000, 3600, now)
    other = _file(tmp_path / "model.bin", 1000, 9 * 3600, now)
    stem = _file(tmp_path / "vocals.wav", 1000, 9 * 3600, now)
    with caplog.at_level(logging.INFO, logger=temp_sweep.__name__):
        assert temp_sweep.sweep([str(tmp_path)], now=now) == (1, 1000)
    assert not old.exists() and recent.exists() and other.exists() and stem.exists()
    assert "Removed 1 leftover temp file(s), 0.0 MB, older than 6 h." in caplog.text


def test_subdirectories_are_left_alone(tmp_path):
    """Only files directly in the temp directories; preprocessing/ and the like are not walked."""
    now = 1_800_000_000.0
    sub = tmp_path / "preprocessing"
    sub.mkdir()
    nested = _file(sub / "tmpzzz.wav", 10, 9 * 3600, now)
    assert temp_sweep.sweep([str(tmp_path)], now=now) == (0, 0)
    assert nested.exists()


def test_the_uvr_preload_folder_is_the_app_s_and_never_swept(tmp_path, caplog):
    """Provisioning's temp_uvr_preload/ (left by a crash mid-download) is neither entered nor reported."""
    now = 1_800_000_000.0
    sub = tmp_path / "temp_uvr_preload"
    sub.mkdir()
    nested = _file(sub / "tmpzzz12345.wav", 10, 9 * 3600, now)
    with caplog.at_level(logging.INFO, logger=temp_sweep.__name__):
        assert temp_sweep.sweep([str(tmp_path)], max_age_sec=0, now=now) == (0, 0)
    assert nested.exists()
    assert "other entries" not in caplog.text


def test_the_preload_folder_name_matches_provisioning():
    """The name the sweep knows is the one provisioning makes, so a rename there fails here."""
    source = inspect.getsource(model_provisioning._uvr_via_separator)
    assert '"temp_uvr_preload"' in source and "temp_uvr_preload" in temp_sweep.APP_SUBDIRS


def test_the_same_directory_twice_or_missing_directories_are_fine(tmp_path):
    """TEMP_DIR and PERSISTENT_TEMP_DIR can be the same, or absent."""
    now = 1_800_000_000.0
    _file(tmp_path / "tmp1_234567.wav", 5, 9 * 3600, now)
    assert temp_sweep.sweep([str(tmp_path), str(tmp_path) + "/", "", str(tmp_path / "missing")], now=now) == (1, 5)


def test_nothing_to_remove_logs_nothing(tmp_path, caplog):
    """No log line when nothing was removed."""
    with caplog.at_level(logging.INFO, logger=temp_sweep.__name__):
        assert temp_sweep.sweep([str(tmp_path)]) == (0, 0)
    assert "leftover" not in caplog.text


def test_leftover_upload_copies_go_too(tmp_path):
    """An upload copied to disk (upload_<hex>.<ext>) that a cancelled request left."""
    now = 1_800_000_000.0
    upload = _file(tmp_path / "upload_037ff44ccd2344748c5a23be997334cb.mka", 100, 7 * 3600, now)
    assert temp_sweep.sweep([str(tmp_path)], now=now) == (1, 100)
    assert not upload.exists()


def test_reset_inside_a_request_keeps_the_middlewares_list_and_its_entries(tmp_path):
    """The route's reset keeps the middleware's list as it is: files tracked before it stay on it."""
    earlier = tmp_path / "upload_early.mka"
    earlier.write_bytes(b"u")

    def inside_request():
        """The middleware sets its list, a file is tracked, then the route resets."""
        middleware_list = utils.RequestFileList()
        utils.REQUEST_TRACKED_FILES_VAR.set(middleware_list)
        utils.track_file(str(earlier))
        utils.THREAD_CONTEXT.reset()
        return middleware_list, utils.get_tracked_files()

    middleware_list, tracked = contextvars.copy_context().run(inside_request)
    assert tracked is middleware_list and middleware_list == [str(earlier)]


def test_a_cancelled_request_still_loses_every_file_it_tracked(tmp_path):
    """Tracked before the reset (the upload) and after it (a prep file); the route is cancelled; the
    middleware's synchronous cleanup removes both."""
    before, after = tmp_path / "upload_x.mka", tmp_path / "tmpprep.wav"
    before.write_bytes(b"u")
    after.write_bytes(b"p")
    middleware_list = utils.RequestFileList()

    async def route():
        """Tracks before and after the reset, then waits until it is cancelled."""
        utils.track_file(str(before))
        utils.THREAD_CONTEXT.reset()
        utils.track_file(str(after))
        await asyncio.sleep(3600)

    async def middleware():
        """Sets the list, cancels the route, and cleans up synchronously, as the real middleware does."""
        utils.REQUEST_TRACKED_FILES_VAR.set(middleware_list)
        task = asyncio.create_task(route())
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        finally:
            utils.cleanup_tracked_files(SimpleNamespace(state=SimpleNamespace(tracked_files=middleware_list)))

    contextvars.copy_context().run(asyncio.run, middleware())
    assert not before.exists() and not after.exists()


def test_reset_outside_a_request_still_starts_a_list():
    """Without the middleware (tests, workers) reset() starts a fresh plain list, as before."""

    def outside():
        """Reset with no request list in the context."""
        utils.REQUEST_TRACKED_FILES_VAR.set(None)
        utils.THREAD_CONTEXT.reset()
        return utils.REQUEST_TRACKED_FILES_VAR.get()

    assert contextvars.copy_context().run(outside) == []


def test_a_file_that_vanishes_or_cannot_be_removed_is_skipped(tmp_path, monkeypatch):
    """A file gone before its stat, or one os.remove refuses, isn't counted, and the sweep goes on."""
    now = 1_000_000.0
    _file(tmp_path / "tmpgone_xyz.wav", 1000, 7 * 3600, now)
    _file(tmp_path / "tmpkept_xyz.wav", 2000, 7 * 3600, now)
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        """Report tmpgone_xyz.wav as already removed by someone else."""
        if str(path).endswith("tmpgone_xyz.wav"):
            raise FileNotFoundError(path)
        return real_stat(path, *args, **kwargs)

    def remove(path):
        """Refuse to remove anything."""
        raise PermissionError(path)

    monkeypatch.setattr(temp_sweep.os, "stat", stat)
    monkeypatch.setattr(temp_sweep.os, "remove", remove)
    assert temp_sweep.sweep([str(tmp_path)], now=now) == (0, 0)
    assert (tmp_path / "tmpkept_xyz.wav").exists()


def test_a_shared_system_temp_root_is_never_swept(tmp_path, monkeypatch):
    """TEMP_DIR can be /tmp itself outside the image; other programs' tmp*.wav there stay."""
    now = 1_000_000.0
    other = _file(tmp_path / "tmpother_xy.wav", 1000, 7 * 3600, now)
    monkeypatch.setattr(temp_sweep.tempfile, "tempdir", str(tmp_path))
    assert temp_sweep.sweep([str(tmp_path), "/tmp", "/var/tmp"], now=now) == (0, 0)
    assert other.exists()


def test_glob_characters_in_a_directory_name_match_only_that_directory(tmp_path):
    """/data/whisper[1] is one directory, not a pattern that also reaches /data/whisper1."""
    now = 1_000_000.0
    odd, lookalike = tmp_path / "whisper[1]", tmp_path / "whisper1"
    odd.mkdir()
    lookalike.mkdir()
    gone = _file(odd / "tmpaaaaaaaa.wav", 100, 7 * 3600, now)
    kept = _file(lookalike / "tmpbbbbbbbb.wav", 100, 7 * 3600, now)
    assert temp_sweep.sweep([str(odd)], now=now) == (1, 100)
    assert not gone.exists() and kept.exists()


def test_an_age_zero_sweep_removes_only_the_app_s_own_names(tmp_path, caplog):
    """On a private tmpfs startup removes leftovers whatever their age, but only names the app
    makes: a host's /dev/shm mounted there by mistake keeps everything else, and it's logged.
    The app's own preprocessing/ folder isn't reported."""
    ours = ("tmpk3_x9qzb.wav", "upload_0123456789abcdef0123456789abcdef.mkv", "selective-music-0123456789abcdef0123456789abcdef.wav")
    for name in (*ours, "pulse-shm-1234", "sem.lock"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "preprocessing").mkdir()
    with caplog.at_level(logging.INFO, logger="modules.core.temp_sweep"):
        count, _ = temp_sweep.sweep([str(tmp_path)], max_age_sec=0)
    assert count == 3
    assert sorted(os.listdir(tmp_path)) == ["preprocessing", "pulse-shm-1234", "sem.lock"]
    assert "Left 2 other entries" in caplog.text


@pytest.mark.parametrize(
    ("ours", "near_miss"),
    [
        ("tmpk3_x9qzb.wav", "tmpnotes.wav"),
        ("tmpk3_x9qzb.wav", "tmpk3_x9qzb.wav.bak"),
        ("upload_0123456789abcdef0123456789abcdef.mka", "upload_holiday.mka"),
        ("upload_0123456789abcdef0123456789abcdef.mka", "upload_0123456789abcdef0123456789abcdef.backup"),
        ("selective-spliced-0123456789abcdef0123456789abcdef.wav", "selective-notes.wav"),
        ("selective-spliced-0123456789abcdef0123456789abcdef.wav", "selective-music-0123456789abcdef0123456789abcdef.txt"),
        ("tmpk3_x9qzb.uvr-full-band.wav", "tmpk3_x9qzb.full-band.wav"),
        ("tmpk3_x9qzb_(Vocals)_UVR-MDX-NET-Inst_HQ_3.wav", "my_(Vocals)_UVR-MDX-NET-Inst_HQ_3.wav"),
        ("tmpk3_x9.uvr-full-band_(Vocals)_UVR-MDX-NET-Inst_HQ_3.wav", "tmpk3_x9_(Vocals)_HQ_3.flac"),
        (".tmpj9lbwpfn_(Vocals)_UVR-MDX-NET-Inst_HQ_3.wav.51rpsoez.wav", ".my_(Vocals)_HQ_3.wav.51rpsoez.wav"),
        ("upload_0123456789abcdef0123456789abcdef.a\\b", "upload_0123456789abcdef0123456789abcdef.toolong"),
    ],
)
def test_a_near_miss_name_survives_an_age_zero_sweep(tmp_path, ours, near_miss):
    """Each pattern matches exactly what the app writes; a user's look-alike file stays."""
    (tmp_path / ours).write_bytes(b"x")
    (tmp_path / near_miss).write_bytes(b"x")
    assert temp_sweep.sweep([str(tmp_path)], max_age_sec=0)[0] == 1
    assert os.listdir(tmp_path) == [near_miss]


@pytest.fixture(name="temp_folders")
def _temp_folders(tmp_path, monkeypatch):
    """The service's two temp folders, each with a ``preprocessing`` folder for UVR's stems."""
    folders = [tmp_path / name for name in ("tmpfs", "tmpfs/preprocessing", "disk", "disk/preprocessing")]
    for folder in folders:
        folder.mkdir()
    monkeypatch.setattr(utils_helpers.config, "TEMP_DIR", str(folders[0]))
    monkeypatch.setattr(utils_helpers.config, "PERSISTENT_TEMP_DIR", str(folders[2]))
    return folders


def test_the_purge_clears_both_temp_folders_and_their_stems(temp_folders):
    """It used to clear only the folder new files would go to right then, and left the other."""
    now = time.time()
    leftovers = [_file(folder / "tmpabc12345_(Vocals)_UVR.wav", 10, 7 * 3600, now) for folder in temp_folders]
    foreign = _file(temp_folders[0] / "settings.json", 10, 99 * 3600, now)
    utils.purge_temporary_assets()
    assert not any(path.exists() for path in leftovers)
    assert foreign.exists()


def test_the_purge_leaves_the_files_of_a_running_job(temp_folders):
    """It used to delete a job's audio and the whole stem folder under it, whatever their age."""
    now = time.time()
    started = 8 * 3600  # a long film on a slow CPU
    audio = _file(temp_folders[0] / "tmpabc12345.wav", 10, started + 60, now)
    stem = _file(temp_folders[1] / "tmpdef45678_(Vocals)_UVR.wav", 10, 60, now)
    utils.purge_temporary_assets(started)
    assert audio.exists() and stem.exists()


def test_the_longest_job_counts_from_when_it_came_in(monkeypatch):
    """Queued and running jobs alike, and nothing with none."""
    monkeypatch.setattr(scheduler.STATE, "task_registry", {})
    assert scheduler.longest_job_sec() == 0
    now = time.time()
    monkeypatch.setattr(scheduler.STATE, "task_registry", {"a": {"start_time": now - 50}, "b": {"start_time": now - 900}})
    assert scheduler.longest_job_sec() == pytest.approx(900, abs=5)
