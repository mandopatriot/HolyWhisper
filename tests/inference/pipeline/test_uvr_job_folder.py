"""UVR's big temporary files go to the job's own folder on persistent storage, also from the worker process."""

import logging
import os
import tempfile
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config, job_temp, utils
from modules.inference.pipeline import preprocessing_worker
from modules.inference.pipeline.preprocessing import chunk_folder

from .test_isolated_preprocessor_unit import FakeChannel, _preprocessor

TASK = "aaaaaaaa-1111-4111-8111-111111111111"


@pytest.fixture(name="job")
def _job(tmp_path, monkeypatch):
    """A running task on a server whose RAM disk is full; its folder on persistent storage."""
    monkeypatch.setattr(config, "PERSISTENT_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "PERSISTENT_TEMP_DIR", str(tmp_path / "shared"))
    monkeypatch.setattr(config, "resolve_temp_dir", lambda *_a: str(tmp_path / "shared"))
    monkeypatch.setattr(tempfile, "mkdtemp", tempfile.mkdtemp)  # restores the unpatched one
    (tmp_path / "shared").mkdir()
    utils.THREAD_CONTEXT.reset()
    utils.THREAD_CONTEXT.task_id = TASK
    yield str(tmp_path / "data" / "tmp" / f"job_{TASK}")
    job_temp.remove_job_dir(config.PERSISTENT_DIR, TASK)
    utils.THREAD_CONTEXT.reset()


def test_the_chunk_folder_is_made_in_the_job_folder(job):
    """audio-separator asks with its own prefix; any other caller still gets the folder it asked for."""
    chunk_folder.install()
    chunk_folder.install()
    assert os.path.dirname(tempfile.mkdtemp(prefix="audio-separator-chunks-")) == job
    other = tempfile.mkdtemp(prefix="other-")
    os.rmdir(other)
    assert os.path.dirname(other) == tempfile.gettempdir()


def test_the_chunk_folder_without_a_job_is_where_it_was(job):
    """No task (a preload, say): the system temp root, as before."""
    utils.THREAD_CONTEXT.task_id = None
    chunk_folder.install()
    folder = tempfile.mkdtemp(prefix="audio-separator-chunks-")
    os.rmdir(folder)
    assert os.path.dirname(folder) == tempfile.gettempdir()


def test_a_killed_workers_chunk_folder_goes_before_the_next_one_is_made(job):
    """Up to 2.5 GB for a long film. The job's other files stay, and so does everything outside the job's folder."""
    chunk_folder.install()
    left = tempfile.mkdtemp(prefix="audio-separator-chunks-")
    kept = [
        os.path.join(job, "voice.wav"),
        os.path.join(job, "pieces", "voice"),
        os.path.join(os.path.dirname(job), "audio-separator-chunks-x"),
    ]
    os.makedirs(os.path.dirname(kept[1]))
    for path in [os.path.join(left, "chunk_0000.wav"), *kept]:
        with open(path, "wb") as file:
            file.write(b"RIFF")
    new = tempfile.mkdtemp(prefix="audio-separator-chunks-")
    assert (os.path.isdir(new), os.path.exists(left)) == (True, False)
    assert all(os.path.exists(path) for path in kept)


def test_the_worker_writes_to_the_folder_the_request_sends(job, monkeypatch):
    """The worker's thread has no task, so it used the shared folder, where a crash leaves files behind.
    The request keeps the folder locked meanwhile."""
    channel = FakeChannel(stream_events=[{"event": "result", "path": "/tmp/stem.wav"}])
    _preprocessor(channel).preprocess_audio("/tmp/clip.wav")
    sent = next(kwargs["job_dir"] for command, kwargs in channel.calls if command == "separate")
    assert sent == job and job_temp._in_use(job)

    used = []
    manager = SimpleNamespace(preprocess_audio=lambda path, **_kw: used.append(config.get_temp_dir()) or path)
    with mock.patch.dict(preprocessing_worker._MANAGERS, {"GPU": manager}):
        list(preprocessing_worker._separate("GPU", "/tmp/clip.wav", job_dir=sent))
        list(preprocessing_worker._separate("GPU", "/tmp/clip.wav"))
    assert used == [job, config.PERSISTENT_TEMP_DIR]


def _separate_in_the_worker(job_dirs):
    """One separation per folder, each asking twice for the temp folder, as the worker process runs them."""
    manager = SimpleNamespace(preprocess_audio=lambda path, **_kw: config.get_temp_dir() and config.get_temp_dir() and path)
    with mock.patch.dict(preprocessing_worker._MANAGERS, {"GPU": manager}):
        for job_dir in job_dirs:
            list(preprocessing_worker._separate("GPU", "/tmp/clip.wav", job_dir=job_dir))


def _announced(caplog):
    return [record.args[0] for record in caplog.records if "short of space" in record.message]


def test_the_worker_names_the_folder_once_for_every_job(job, tmp_path, caplog):
    """The worker has no task id, so it remembered "None" and stayed silent after its first job."""
    caplog.set_level(logging.INFO, logger="modules.core.job_temp")
    utils.THREAD_CONTEXT.task_id = None
    other = str(tmp_path / "data" / "tmp" / "job_other")
    _separate_in_the_worker([job, other, job])
    assert _announced(caplog) == [job, other]


def test_a_job_that_overflowed_before_isolation_is_not_named_again(job, caplog):
    """The request and the worker are two processes, and the job still logs the line once."""
    caplog.set_level(logging.INFO, logger="modules.core.job_temp")
    assert config.get_temp_dir() == job
    _separate_in_the_worker([job])
    assert _announced(caplog) == [job]


def test_a_folder_that_takes_no_marker_is_still_named(job, caplog):
    """A full or failing disk: only a marker that is there says the line was logged."""
    caplog.set_level(logging.INFO, logger="modules.core.job_temp")
    with mock.patch.object(job_temp.os, "open", side_effect=OSError(28, "No space left on device")):
        assert config.get_temp_dir() == job
    assert _announced(caplog) == [job]


@pytest.mark.parametrize("running", [False, True])
def test_a_cancelled_separation_leaves_no_folder_behind(job, monkeypatch, running):
    """The request removes its folder at once, the separation then writes its last file. A folder still in use stays."""
    started, removed = threading.Event(), threading.Event()

    def separate(*_args, yield_cb, **_kwargs):
        started.set()
        assert removed.wait(10)
        with open(os.path.join(job_temp.task_dir(config.PERSISTENT_DIR), "chunk.wav"), "wb"):
            pass
        yield_cb()

    job_temp.task_dir(config.PERSISTENT_DIR)
    monkeypatch.setattr(preprocessing_worker, "_get", lambda _handle: SimpleNamespace(preprocess_audio=separate))
    monkeypatch.setattr(preprocessing_worker, "_HEARTBEAT_SEC", 0.01)
    stream = preprocessing_worker._separate("h", "/tmp/clip.wav", job_dir=job)
    next(stream)
    assert started.wait(10)
    if not running:
        job_temp.remove_job_dir(config.PERSISTENT_DIR, TASK)
    removed.set()
    stream.close()
    assert os.path.isdir(job) is running


def test_only_a_job_folder_is_removed_as_an_orphan(tmp_path):
    """It deletes a whole tree, so any other path stays, whoever asks."""
    (tmp_path / "library").mkdir()
    job_temp.remove_orphan(str(tmp_path / "library"))
    job_temp.remove_orphan(None)
    assert (tmp_path / "library").is_dir()
