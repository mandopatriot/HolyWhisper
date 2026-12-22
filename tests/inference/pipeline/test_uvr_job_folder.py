"""UVR's big temporary files go to the job's own folder on persistent storage, also from the worker process."""

import os
import tempfile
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
