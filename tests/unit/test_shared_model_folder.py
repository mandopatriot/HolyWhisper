"""Two containers with one model folder: the second waits for the first one's download instead of deleting it.

Threads stand in for the containers. Each opens the lock file for itself, and flock treats them like two processes.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import logging
import os
import stat
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules.core import download_lock, model_integrity, model_provisioning, nemo_catalog
from modules.inference.engines import faster_whisper_engine, intel_engine
from modules.inference.pipeline.preprocessing import helpers

_PARAKEET = next(iter(nemo_catalog.CATALOG.values()))


@pytest.fixture(autouse=True)
def _own_downloads_and_short_waits(monkeypatch):
    """What may be deleted at all is test_model_ownership.py's subject."""
    monkeypatch.setattr(model_integrity.model_ownership, "is_own_download", lambda _path: True)
    monkeypatch.setattr(download_lock, "POLL_SEC", 0.01)


class _Container:
    """One container's start: it downloads the model into ``folder`` and stops halfway until it may go on."""

    def __init__(self, folder: Path, *, fails: bool = False):
        self.folder, self.fails, self.downloads, self.result = folder, fails, 0, None
        self.halfway, self.go_on = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _download(self):
        self.downloads += 1
        self.folder.mkdir(exist_ok=True)
        (self.folder / "model.bin.incomplete").write_bytes(b"half")
        self.halfway.set()
        assert self.go_on.wait(20)
        if self.fails:
            raise OSError("the line is gone")
        (self.folder / "model.bin.incomplete").rename(self.folder / "model.bin")

    def _run(self):
        self.result = model_integrity.download_with_integrity_retry(self._download, _is_whole, self.folder)

    def start(self) -> _Container:
        """Start, and give it half a second to do what it does first."""
        self._thread.start()
        self.halfway.wait(0.5)
        return self

    def finish(self) -> bool | None:
        """Let the download go on, and give back what the start ended with."""
        self.go_on.set()
        self._thread.join(20)
        return self.result


def _is_whole(folder) -> bool:
    return (Path(folder) / "model.bin").is_file()


def test_the_second_container_waits_and_takes_the_first_one_s_model(tmp_path):
    """One download for both, and nobody deletes the other's."""
    first, second = _Container(tmp_path / "whisper").start(), _Container(tmp_path / "whisper").start()
    assert not second.halfway.is_set()
    assert (tmp_path / "whisper" / "model.bin.incomplete").exists()
    assert first.finish() is True
    assert second.finish() is True
    assert (first.downloads, second.downloads) == (1, 0)


def test_the_second_container_downloads_when_the_first_one_failed(tmp_path):
    """The first one's lock ends with its last try. What it left goes, and the second makes its own download."""
    first, second = _Container(tmp_path / "whisper", fails=True).start(), _Container(tmp_path / "whisper").start()
    second.go_on.set()
    assert first.finish() is False
    assert second.finish() is True
    assert (first.downloads, second.downloads) == (2, 1)


@pytest.mark.parametrize("engine", ["FASTER-WHISPER", "INTEL-WHISPER"])
def test_a_job_doesn_t_delete_what_another_container_is_downloading(tmp_path, monkeypatch, engine):
    """Both started without network. Then one's job downloads the model, and the other's finds half of it."""
    folder = tmp_path / "whisper"
    first, second = _Container(folder).start(), _Container(folder)
    model = SimpleNamespace()
    for check in ("verify_ct2_model_dir", "verify_openvino_model_dir"):
        monkeypatch.setattr(model_integrity, check, _is_whole)
    monkeypatch.setattr(
        model_provisioning,
        "ensure_openvino_whisper",
        lambda path: model_integrity.download_with_integrity_retry(second._download, _is_whole, path),
    )

    def _load(path, *_args):
        if not _is_whole(path):
            raise RuntimeError("Unable to open file 'model.bin'")
        return model

    monkeypatch.setattr(faster_whisper_engine, "_init_whisper_model", _load)
    monkeypatch.setattr(intel_engine, "_init_intel_pipeline", _load)

    def _job():
        if engine == "FASTER-WHISPER":
            return faster_whisper_engine.FasterWhisperEngine(str(folder), device="cpu").model
        return intel_engine.IntelWhisperEngine(str(folder), "GPU").pipeline

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(_job)
        assert not wait([job], 0.5).done
        assert (folder / "model.bin.incomplete").exists()
        assert first.finish() is True
        assert job.result(20) is model
    assert (first.downloads, second.downloads) == (1, 0)


@pytest.mark.parametrize("answer", [errno.ENOLCK, errno.EOPNOTSUPP])
def test_a_share_without_locks_still_gets_its_model(tmp_path, monkeypatch, caplog, answer):
    """The start goes on without the lock, and the log says what that means."""

    def refuse(*_args):
        raise OSError(answer, "no locks here")

    monkeypatch.setattr(download_lock.fcntl, "flock", refuse)
    assert _Container(tmp_path / "whisper").start().finish() is True
    assert "No file locks in the model folder" in caplog.text


@pytest.mark.parametrize("refusal", [errno.EACCES, errno.EAGAIN], ids=["an SMB share", "a disk"])
def test_a_lock_somebody_has_is_waited_for(tmp_path, monkeypatch, refusal):
    """Linux answers EACCES on an SMB share. Taken for a share without locks, both downloaded, and the second deleted the first's."""
    flock = fcntl.flock

    def _flock(*args):
        try:
            flock(*args)
        except BlockingIOError as exc:
            raise OSError(refusal, os.strerror(refusal)) from exc

    monkeypatch.setattr(download_lock.fcntl, "flock", _flock)
    first, second = _Container(tmp_path / "whisper").start(), _Container(tmp_path / "whisper").start()
    assert not second.halfway.is_set()
    assert first.finish() is True and second.finish() is True
    assert (first.downloads, second.downloads) == (1, 0)


def test_a_share_that_refuses_every_lock_is_given_up(tmp_path, monkeypatch, caplog):
    """That looks like a lock somebody has. The start goes on when nothing was written for a while."""

    def _refuse(*_args):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(download_lock, "STALL_SEC", 0.2)
    monkeypatch.setattr(download_lock.fcntl, "flock", _refuse)
    assert _Container(tmp_path / "whisper").start().finish() is True
    assert "Nothing was written for" in caplog.text


def test_other_downloads_keep_no_stale_lock_alive(tmp_path, monkeypatch):
    """The machine went away before its model had a folder. A third container goes on writing beside it."""
    monkeypatch.setattr(download_lock, "STALL_SEC", 0.3)
    over = threading.Event()

    def _write():
        while not over.wait(0.02):
            with open(tmp_path / "another model", "ab") as file:
                file.write(b"x")

    writer = threading.Thread(target=_write)
    writer.start()
    try:
        with download_lock.held(tmp_path / "whisper"):
            assert _Container(tmp_path / "whisper").start().halfway.wait(5)
    finally:
        over.set()
        writer.join()


def test_the_file_a_direct_download_fills_counts_as_written(tmp_path, monkeypatch):
    """A model of one file has no folder, and it gets its own name at the end."""
    monkeypatch.setattr(download_lock, "STALL_SEC", 1.5)
    waiting = threading.Event()

    def _second():
        with download_lock.held(tmp_path / "model.onnx"):
            waiting.set()

    second = threading.Thread(target=_second, daemon=True)
    with download_lock.held(tmp_path / "model.onnx"):
        second.start()
        for size in range(10):
            (tmp_path / f"{download_lock.PART_PREFIX}abc").write_bytes(b"x" * size)
            assert not waiting.wait(0.2)
    second.join(5)
    assert waiting.is_set()


def test_a_job_doesn_t_delete_the_isolation_model_another_container_downloads(tmp_path, monkeypatch):
    """audio-separator writes to the file's final name, so half a download looks like a broken file."""
    model = tmp_path / "UVR-MDX-NET-Inst_HQ_3.onnx"
    monkeypatch.setattr(model_integrity, "verify_onnx_model_file", lambda path, **_kwargs: Path(path).read_bytes() == b"whole")
    downloads = []

    def _library(_self, name):
        downloads.append(name)
        model.write_bytes(b"whole")
        return (name, "MDX", name, str(model), None)

    fetch = getattr(helpers, "_make_safe_download_model_files")(_library)
    separator = SimpleNamespace(model_file_dir=str(tmp_path))
    with ThreadPoolExecutor(1) as pool:
        with download_lock.held(model):
            model.write_bytes(b"half")
            job = pool.submit(fetch, separator, model.name)
            assert not wait([job], 0.5).done
            assert model.read_bytes() == b"half"
            model.write_bytes(b"whole")
        assert job.result(20)[3] == str(model)
    assert not downloads


def test_an_own_isolation_model_that_is_there_needs_no_lock(tmp_path, monkeypatch):
    """Nothing is downloaded. On a share that refuses every lock each load waited a quarter of an hour. One that's missing takes it."""
    taken = []

    @contextlib.contextmanager
    def _held(target):
        taken.append(Path(target).name)
        yield

    monkeypatch.setattr(helpers.download_lock, "held", _held)
    fetch = getattr(helpers, "_make_safe_download_model_files")(lambda _self, name: (name, "MDX", name, "path", None))
    (tmp_path / "own.onnx").write_bytes(b"whole")
    for name in ("own.onnx", "missing.onnx"):
        assert fetch(SimpleNamespace(model_file_dir=str(tmp_path)), name)[0] == name
    assert taken == ["missing.onnx"]


def test_a_start_that_holds_the_lock_can_download_through_the_library(tmp_path):
    """Its download goes through the function that takes the lock for a job. It would wait for itself."""
    fetch = getattr(helpers, "_make_safe_download_model_files")(lambda _self, name: (name, "MDX", name, "path", None))
    with download_lock.held(tmp_path / "UVR-MDX-NET-Inst_HQ_3.onnx"):
        assert fetch(SimpleNamespace(model_file_dir=str(tmp_path)), "UVR-MDX-NET-Inst_HQ_3.onnx")[1] == "MDX"


def test_a_container_with_another_user_can_lock_too(tmp_path, monkeypatch):
    """It may only read the first one's file. That has to be enough, for taking the lock and for keeping others out."""
    lock, opened, read = tmp_path / ".whisper.lock", os.open, []

    def as_another_user(file, flags, *args, **kwargs):
        if str(file) == str(lock) and flags & os.O_RDWR:
            raise PermissionError(errno.EACCES, "another user's file")
        read.extend([file] if str(file) == str(lock) else [])
        return opened(file, flags, *args, **kwargs)

    lock.touch()
    with open(lock, encoding="utf-8") as third:
        monkeypatch.setattr(download_lock.os, "open", as_another_user)
        with download_lock.held(tmp_path / "whisper"):
            assert read == [lock]
            with pytest.raises(BlockingIOError):
                fcntl.flock(third, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(third, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_only_its_owner_can_write_to_the_lock_file(tmp_path):
    """Also where the umask would allow more."""
    before = os.umask(0)
    try:
        with download_lock.held(tmp_path / "whisper"):
            assert stat.S_IMODE((tmp_path / ".whisper.lock").stat().st_mode) == 0o644
    finally:
        os.umask(before)


def test_a_link_in_the_lock_files_place_opens_nothing(tmp_path):
    """Others may write to the folder, and a link would have made an empty file wherever it points."""
    (tmp_path / ".whisper.lock").symlink_to(tmp_path / "elsewhere")
    with download_lock.held(tmp_path / "whisper"):
        assert not (tmp_path / "elsewhere").exists()


def test_a_lock_file_that_can_t_be_made_doesn_t_stop_the_download(tmp_path, monkeypatch):
    """Its place is a folder here, which no open() turns into a file."""
    (tmp_path / ".whisper.lock").mkdir()
    assert _Container(tmp_path / "whisper").start().finish() is True
    monkeypatch.setattr(download_lock, "fcntl", None)
    assert _Container(tmp_path / "windows").start().finish() is True


def test_a_lock_nobody_works_under_is_passed_over(tmp_path, monkeypatch, caplog):
    """A share can keep the lock of a machine that is gone. When nothing is written for a while, the start goes on."""
    monkeypatch.setattr(download_lock, "STALL_SEC", 0.2)
    with download_lock.held(tmp_path / "whisper"):
        assert _Container(tmp_path / "whisper").start().finish() is True
    assert "Nothing was written for" in caplog.text


def test_a_slow_download_is_waited_for_as_long_as_it_writes(tmp_path, monkeypatch):
    """Only the pause since the last write counts, not the whole time."""
    monkeypatch.setattr(download_lock, "STALL_SEC", 1.5)  # a second more than a start takes, for a busy machine
    first, second = _Container(tmp_path / "whisper").start(), _Container(tmp_path / "whisper").start()
    for size in range(5, 16):
        (tmp_path / "whisper" / "model.bin.incomplete").write_bytes(b"x" * size)
        assert not second.halfway.wait(0.2)
    assert first.finish() is True
    assert second.finish() is True
    assert second.downloads == 0


def test_a_model_that_is_there_needs_no_lock(tmp_path, caplog):
    """So a start with its models in place never asks the share for one, and leaves no lock file."""
    (tmp_path / "whisper").mkdir()
    (tmp_path / "whisper" / "model.bin").write_bytes(b"whole")
    assert _Container(tmp_path / "whisper").start().finish() is True
    assert not (tmp_path / ".whisper.lock").exists()
    with download_lock.held(tmp_path / "whisper"), caplog.at_level(logging.INFO):
        assert _Container(tmp_path / "whisper").start().finish() is True
    assert "Waiting for it" not in caplog.text


def test_a_second_container_doesn_t_fill_in_a_parakeet_model_that_is_being_downloaded(tmp_path, monkeypatch):
    """An unfinished PARAKEET folder is completed in place first. That waits too, and then nothing is missing."""
    folder = tmp_path / _PARAKEET.name
    monkeypatch.setattr(model_integrity, "verify_nemo_onnx_dir", lambda path, _required: _is_whole(path))
    asked = threading.Event()
    monkeypatch.setattr(model_provisioning.importlib, "import_module", lambda _name: asked.set())
    first = _Container(folder).start()
    second = threading.Thread(target=model_provisioning.ensure_nemo_onnx, args=(folder, _PARAKEET, [None]), daemon=True)
    second.start()
    assert not asked.wait(0.5)
    assert first.finish() is True
    second.join(20)
    assert not second.is_alive()
    assert not asked.is_set()
