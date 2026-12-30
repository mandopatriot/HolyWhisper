"""Temp space per job: the overflow folder, the startup report and each job's peak use."""

from __future__ import annotations

import errno
import logging
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import job_temp, utils

T1, T2, T3 = (f"{n}" * 8 + "-1111-4111-8111-" + "1" * 12 for n in "abc")


@pytest.fixture(autouse=True)
def _no_freshness_wait(monkeypatch):
    """Folders made in a test are seconds old; the sweep's freshness guard has its own test."""
    monkeypatch.setattr(job_temp, "FRESH_SEC", 0)
    monkeypatch.setattr(job_temp, "SAMPLE_EVERY_SEC", 0)
    monkeypatch.setattr(job_temp, "_TMPFS", {})


@pytest.fixture(name="folders")
def _folders(tmp_path):
    persistent = tmp_path / "data"
    persistent_temp = tmp_path / "model_cache" / "temp"
    tmpfs = tmp_path / "tmpfs"
    for folder in (persistent, persistent_temp, tmpfs):
        folder.mkdir(parents=True)
    return SimpleNamespace(persistent=str(persistent), persistent_temp=str(persistent_temp), tmpfs=str(tmpfs))


def test_a_task_that_falls_back_gets_its_own_folder_once_logged(folders, monkeypatch, caplog):
    """The persistent fallback becomes the running task's own folder, announced once."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", T1, raising=False)
    with caplog.at_level(logging.INFO, logger="modules.core.job_temp"):
        first = job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent)
        second = job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent)
    assert first == second == f"{folders.persistent}/tmp/job_{T1}"
    assert caplog.text.count("short of space for this job") == 1
    job_temp.remove_job_dir(folders.persistent, T1)


def test_the_temp_folder_itself_and_tasks_outside_a_job_are_unchanged(folders, monkeypatch):
    """No fallback, or no running task: the chosen folder is returned as it is."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", T1, raising=False)
    assert job_temp.choose(folders.tmpfs, folders.persistent_temp, folders.persistent) == folders.tmpfs
    monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", None, raising=False)
    assert job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent) == folders.persistent_temp


@pytest.mark.skipif(job_temp.fcntl is None, reason="no flock")
def test_two_threads_of_a_task_making_its_folder_at_once_never_wait_for_each_other(folders, monkeypatch):
    """Both can find it unlocked. The second must not wait for a lock the task keeps to its end."""
    folder = f"{folders.persistent}/tmp/job_{T1}"
    job_temp.os.makedirs(folder)
    job_temp._hold(T1, folder)
    with monkeypatch.context() as patched:
        patched.setattr(job_temp, "_HELD", {})
        second = threading.Thread(target=job_temp._hold, args=(T1, folder), daemon=True)
        second.start()
        second.join(5)
    assert not second.is_alive()
    assert job_temp._in_use(folder)
    job_temp.remove_job_dir(folders.persistent, T1)


def test_a_finished_task_s_folder_is_removed_with_its_files(folders, monkeypatch):
    """The task's overflow folder goes when it ends, files and all."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", T2, raising=False)
    folder = job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent)
    with open(f"{folder}/part.wav", "wb") as handle:
        handle.write(b"x" * 10)
    job_temp.remove_job_dir(folders.persistent, T2)
    assert not job_temp.os.path.exists(folder)


def test_startup_removes_leftover_job_folders_only(folders):
    """A crash leaves job folders behind; startup removes them and nothing else under tmp/."""
    parent = job_temp.parent_dir(folders.persistent)
    job_temp.os.makedirs(f"{parent}/job_{T1}/sub")
    job_temp.os.makedirs(f"{parent}/keep")
    assert job_temp.sweep_job_dirs(folders.persistent) == 1
    assert sorted(job_temp.os.listdir(parent)) == ["keep"]


def test_the_mount_type_comes_from_the_longest_matching_mount(tmp_path):
    """/tmp/whisper on a tmpfs inside an overlay root reads as tmpfs, its parent as overlay."""
    mounts = "overlay / overlay rw 0 0\ntmpfs /tmp/whisper tmpfs rw 0 0\n"
    with (
        mock.patch("builtins.open", mock.mock_open(read_data=mounts)),
        mock.patch.object(job_temp.os.path, "realpath", side_effect=lambda p: p),
    ):
        assert job_temp._mount_type("/tmp/whisper") == "tmpfs"
        assert job_temp._mount_type("/tmp/whisper/sub") == "tmpfs"
        assert job_temp._mount_type("/tmp/whisper-old") == "overlay"


def test_the_startup_line_names_tmpfs_or_disk_and_the_size(tmp_path, caplog):
    """One line with the kind and the size, so a missing tmpfs mount is visible in the log."""
    usage = SimpleNamespace(total=4_000_000_000, used=0, free=3_000_000_000)
    with (
        mock.patch.object(job_temp.shutil, "disk_usage", return_value=usage),
        mock.patch.object(job_temp, "_mount_type", return_value="tmpfs"),
        caplog.at_level(logging.INFO, logger="modules.core.job_temp"),
    ):
        job_temp.log_temp_dir(str(tmp_path))
    assert "tmpfs (RAM), 4.0 GB, 3.0 GB free" in caplog.text
    with (
        mock.patch.object(job_temp.shutil, "disk_usage", return_value=usage),
        mock.patch.object(job_temp, "_mount_type", return_value="ext4"),
        caplog.at_level(logging.INFO, logger="modules.core.job_temp"),
    ):
        job_temp.log_temp_dir(str(tmp_path))
    assert ": disk, 4.0 GB" in caplog.text


def test_the_peak_is_the_highest_sample_and_is_logged_once(tmp_path, caplog):
    """Samples keep the highest of each figure; the log line reports them and forgets the task."""
    big = tmp_path / "big.wav"
    big.write_bytes(b"x" * 3_000_000)
    small = tmp_path / "small.wav"
    small.write_bytes(b"x" * 1_000_000)
    used = iter([5_000_000, 9_000_000, 2_000_000])
    with (
        mock.patch.object(job_temp.shutil, "disk_usage", side_effect=lambda _p: SimpleNamespace(used=next(used))),
        mock.patch.object(job_temp, "_mount_type", return_value="tmpfs"),
    ):
        job_temp.sample(T3, [str(small)], str(tmp_path))
        job_temp.sample(T3, [str(small), str(big)], str(tmp_path))
        job_temp.sample(T3, [str(small)], str(tmp_path))
    with caplog.at_level(logging.INFO, logger="modules.core.job_temp"):
        job_temp.log_peak(T3)
        job_temp.log_peak(T3)
    assert caplog.text.count("Peak temp use") == 1
    assert "4.0 MB of its own files" in caplog.text
    assert "the tmpfs peaked at 9.0 MB in use" in caplog.text


def test_anything_but_a_task_id_never_names_a_folder(folders, monkeypatch):
    """A task id is a uuid; anything else (a path, "..") keeps the shared fallback and removes nothing."""
    for bad in ("../../etc", "a/b", "..", "not-a-uuid"):
        monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", bad, raising=False)
        assert job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent) == folders.persistent_temp
    job_temp.remove_job_dir(folders.persistent, "..")
    assert job_temp.os.path.isdir(folders.persistent)


def test_the_sweep_leaves_other_folders_and_links_alone(folders, tmp_path):
    """Only job_<uuid> folders go: not job_something, and not a link to elsewhere."""
    parent = job_temp.parent_dir(folders.persistent)
    job_temp.os.makedirs(f"{parent}/job_backup")
    outside = tmp_path / "outside"
    outside.mkdir()
    job_temp.os.symlink(outside, f"{parent}/job_{T2}")
    assert job_temp.sweep_job_dirs(folders.persistent) == 0
    assert outside.is_dir()
    assert sorted(job_temp.os.listdir(parent)) == ["job_backup", f"job_{T2}"]


def test_finishing_a_task_never_raises_and_still_removes_its_folder(folders, monkeypatch):
    """A failure in the bookkeeping is logged, the task is finalized, and its folder still goes."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", T3, raising=False)
    folder = job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent)
    with mock.patch.object(job_temp, "sample", side_effect=RuntimeError("boom")):
        job_temp.finish(T3, [], folders.tmpfs, folders.persistent)
    assert not job_temp.os.path.exists(folder)


def test_sampling_never_fails_the_task(tmp_path):
    """Sampling runs inside the task's progress updates: an odd path list must not raise."""
    job_temp.sample(T1, [object()], str(tmp_path))
    job_temp.sample(T1, None, str(tmp_path))
    job_temp.log_peak(T1)


def test_only_a_fresh_tmpfs_at_the_folder_is_emptied_at_startup():
    """Compose's own tmpfs counts as private. A bind mount (even of a host tmpfs folder), a tmpfs
    mounted elsewhere, or a plain folder doesn't, so startup never empties a shared folder.
    The rows are as dev01's docker 29 reports them for --tmpfs and for -v /dev/shm/x:/tmp/whisper."""
    fresh = "709 696 0:100 / /tmp/whisper rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs rw,inode64\n"
    bound = "708 696 0:27 /wpa-probe /tmp/whisper rw,nosuid,nodev - tmpfs tmpfs rw,inode64\n"
    elsewhere = "700 696 0:90 / /tmp rw - tmpfs tmpfs rw\n"
    on_disk = "701 696 8:1 / / rw - ext4 /dev/sda1 rw\n"
    for info, expected in ((fresh, True), (bound, False), (elsewhere + on_disk, False)):
        with (
            mock.patch("builtins.open", mock.mock_open(read_data=info)),
            mock.patch.object(job_temp.os.path, "realpath", side_effect=lambda p: p),
        ):
            assert job_temp.is_private_tmpfs("/tmp/whisper") is expected, info


def test_startup_keeps_the_age_guard_for_a_shared_temp_folder():
    """Startup empties TEMP_DIR only when it's a private tmpfs; any other folder keeps the 6 h guard."""
    with mock.patch.object(job_temp, "is_private_tmpfs", return_value=False):
        assert job_temp.startup_sweep_age("/tmp/whisper", 21600) == 21600
    with mock.patch.object(job_temp, "is_private_tmpfs", return_value=True):
        assert job_temp.startup_sweep_age("/tmp/whisper", 21600) == 0


def test_sampling_does_not_follow_symlinks(tmp_path):
    """A tracked link to a big folder elsewhere adds nothing and isn't walked."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "big.bin").write_bytes(b"x" * 5_000_000)
    link = tmp_path / "link"
    link.symlink_to(elsewhere)
    assert job_temp._size(str(link)) == 0


def test_failures_fall_back_quietly(folders, monkeypatch, tmp_path):
    """Each probe that can't run gives a safe answer instead of raising."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", T1, raising=False)
    with mock.patch.object(job_temp.os, "makedirs", side_effect=OSError("read-only")):
        assert job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent) == folders.persistent_temp
    with mock.patch("builtins.open", side_effect=OSError("no proc")):
        assert job_temp._mount_entries() == []
        assert job_temp._mountinfo() == []
        assert job_temp._mount_type("/tmp/whisper") == "unknown"
    assert job_temp._mountinfo_row(["too", "short"]) is None
    with (
        mock.patch.object(job_temp.shutil, "disk_usage", side_effect=OSError("gone")),
        mock.patch.object(job_temp, "_mount_type", return_value="tmpfs"),
    ):
        job_temp.log_temp_dir(str(tmp_path))
        assert job_temp._used(str(tmp_path)) == 0
    with mock.patch.object(job_temp.os.path, "getsize", side_effect=OSError("vanished")):
        assert job_temp._size(str(tmp_path / "missing.wav")) == 0


def test_the_size_of_a_folder_is_the_sum_of_its_files(tmp_path):
    """A tracked folder counts the files inside it, one level down and deeper."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.wav").write_bytes(b"x" * 10)
    (tmp_path / "sub" / "b.wav").write_bytes(b"x" * 5)
    assert job_temp._size(str(tmp_path)) == 15


def test_startup_leaves_a_folder_another_instance_is_using(folders, monkeypatch):
    """Two instances can share PERSISTENT_DIR: a running task's folder is locked, so the other
    instance's startup sweep skips it; once the task ends, a leftover would go."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", T1, raising=False)
    folder = job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent)
    assert job_temp.sweep_job_dirs(folders.persistent) == 0
    assert job_temp.os.path.isdir(folder)
    job_temp.remove_job_dir(folders.persistent, T1)
    job_temp.os.makedirs(folder)
    assert job_temp.sweep_job_dirs(folders.persistent) == 1


def test_glob_characters_in_the_data_folder_reach_only_that_folder(tmp_path):
    """/data[1] is one folder, not a pattern that also sweeps /data1's job folders."""
    odd, lookalike = tmp_path / "data[1]", tmp_path / "data1"
    for base in (odd, lookalike):
        job_temp.os.makedirs(f"{job_temp.parent_dir(str(base))}/job_{T2}")
    assert job_temp.sweep_job_dirs(str(odd)) == 1
    assert job_temp.os.path.isdir(f"{job_temp.parent_dir(str(lookalike))}/job_{T2}")


def test_without_flock_nothing_is_locked(folders, monkeypatch):
    """On a platform without flock the folder is simply never reported in use."""
    monkeypatch.setattr(job_temp, "fcntl", None)
    job_temp._hold(T3, folders.persistent)
    assert job_temp._in_use(folders.persistent) is False
    assert T3 not in job_temp._HELD


@pytest.mark.skipif(job_temp.fcntl is None, reason="no flock")
@pytest.mark.parametrize("answer", [errno.ENOLCK, errno.EOPNOTSUPP])
def test_a_mount_without_file_locks_does_not_stop_the_start(folders, monkeypatch, caplog, answer):
    """The sweep can't tell there whether another instance uses a folder: it warns once and leaves them all. A job still gets its folder."""
    monkeypatch.setattr(job_temp.fcntl, "flock", mock.Mock(side_effect=OSError(answer, "no locks here")))
    leftovers = [f"{job_temp.parent_dir(folders.persistent)}/job_{task}" for task in (T1, T2)]
    for leftover in leftovers:
        job_temp.os.makedirs(leftover)
    assert job_temp.sweep_job_dirs(folders.persistent) == 0
    assert all(map(job_temp.os.path.isdir, leftovers))
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    monkeypatch.setattr(utils.THREAD_CONTEXT, "task_id", T3, raising=False)
    folder = job_temp.choose(folders.persistent_temp, folders.persistent_temp, folders.persistent)
    assert job_temp.os.path.isdir(folder)
    job_temp.remove_job_dir(folders.persistent, T3)
    assert not job_temp.os.path.exists(folder)


def test_a_lock_that_cannot_be_opened_is_skipped(tmp_path):
    """A folder that's gone or unwritable is neither held nor reported in use."""
    missing = str(tmp_path / "gone")
    job_temp._hold(T3, missing)
    assert T3 not in job_temp._HELD
    assert job_temp._in_use(missing) is False


def test_a_folder_just_made_is_left_until_it_has_had_time_to_be_locked(folders, monkeypatch):
    """Another instance creates a job folder and locks it a moment later: a sweep in between keeps
    a folder younger than FRESH_SEC, and removes it once it's older and still unlocked."""
    monkeypatch.setattr(job_temp, "FRESH_SEC", 60)
    folder = f"{job_temp.parent_dir(folders.persistent)}/job_{T1}"
    job_temp.os.makedirs(folder)
    assert job_temp.sweep_job_dirs(folders.persistent) == 0
    old = job_temp.time.time() - 120
    job_temp.os.utime(folder, (old, old))
    assert job_temp.sweep_job_dirs(folders.persistent) == 1
    with mock.patch.object(job_temp.os.path, "getmtime", side_effect=OSError("gone")):
        assert job_temp._age(folder) == 0.0


def test_no_task_while_utils_is_still_importing(monkeypatch):
    """config computes TEMP_DIR while utils, which imports it, is half made and has no
    THREAD_CONTEXT yet: that reads as no running task, not an error."""
    monkeypatch.setitem(job_temp.sys.modules, "modules.core.utils", SimpleNamespace())
    assert job_temp._from_context("task_id") is None


def test_on_disk_only_the_job_s_own_files_are_reported(tmp_path, caplog):
    """A disk-backed temp folder's usage is the whole filesystem's, so it isn't reported."""
    (tmp_path / "part.wav").write_bytes(b"x" * 2_000_000)
    with mock.patch.object(job_temp, "_mount_type", return_value="ext4"):
        job_temp.sample(T2, [str(tmp_path / "part.wav")], str(tmp_path))
    with caplog.at_level(logging.INFO, logger="modules.core.job_temp"):
        job_temp.log_peak(T2)
    assert "2.0 MB of its own files (disk-backed; folder usage not measured)" in caplog.text
    assert "peaked" not in caplog.text


def test_samples_are_throttled_per_task_but_the_end_always_samples(tmp_path, monkeypatch):
    """A burst of stage updates walks the files once per SAMPLE_EVERY_SEC; finish always samples."""
    monkeypatch.setattr(job_temp, "SAMPLE_EVERY_SEC", 60)
    walks = []
    monkeypatch.setattr(job_temp, "_size", lambda path: walks.append(path) or 1)
    for _ in range(5):
        job_temp.sample(T1, ["a.wav"], str(tmp_path))
    assert len(walks) == 1
    job_temp.sample(T1, ["a.wav"], str(tmp_path), force=True)
    assert len(walks) == 2
    job_temp.log_peak(T1)
    job_temp.sample(T1, ["a.wav"], str(tmp_path))
    assert len(walks) == 3


def test_the_tmpfs_reading_is_taken_on_every_sample_even_when_the_walk_is_throttled(tmp_path, monkeypatch):
    """A spike between two walks still counts: the in-use reading isn't throttled, only the walk."""
    monkeypatch.setattr(job_temp, "SAMPLE_EVERY_SEC", 60)
    monkeypatch.setattr(job_temp, "_size", lambda path: 1_000_000)
    used = iter([2_000_000, 9_000_000, 3_000_000])
    with (
        mock.patch.object(job_temp.shutil, "disk_usage", side_effect=lambda _p: SimpleNamespace(used=next(used))),
        mock.patch.object(job_temp, "_mount_type", return_value="tmpfs") as mount_type,
    ):
        for _ in range(3):
            job_temp.sample(T3, ["a.wav"], str(tmp_path))
    assert job_temp._PEAKS[T3] == (1_000_000, 9_000_000)
    assert mount_type.call_count == 1
    job_temp.log_peak(T3)
