"""A job that is cancelled while its finished voice is being written doesn't leave the voice behind.

The voice went on the job's list only after the last look at whether the job goes on. A job cancelled in between
left it in the folder until the clean-up of old files, up to 635 MB for each hour of film.
"""

import threading
import types
from pathlib import Path

import pytest

from modules.core import utils
from modules.inference.pipeline import preprocessing, preprocessing_worker


class _JobCancelled(Exception):
    """What the request raises when its job was cancelled."""


class _Job:
    """One isolation up to its last step: the voice and a second stem are written, and the cancel comes meanwhile."""

    def __init__(self, folder):
        self.folder, self.audio = folder, folder / "film.wav"
        self.audio.write_bytes(b"sound")
        self.written, self.goes_on = threading.Event(), threading.Event()
        self.goes_on.set()

    def isolate(self, _separator, _audio_path, yield_cb=None):
        """Stand in for the isolation, which asks nobody while it writes."""
        assert callable(yield_cb)
        stems = ["film_(Vocals).wav", "film_(Instrumental).wav"]
        for stem in stems:
            (self.folder / stem).write_bytes(b"voice")
        self.written.set()
        assert self.goes_on.wait(timeout=20), "the test must let the isolation end"
        return stems, types.SimpleNamespace(output_dir=str(self.folder))

    def left(self):
        """The files in the folder."""
        return sorted(path.name for path in self.folder.iterdir())


@pytest.fixture(name="job")
def _job(tmp_path, monkeypatch):
    """The job, with a manager for its unit that writes into the test's folder."""
    job = _Job(tmp_path)
    monkeypatch.setattr(preprocessing, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(utils, "prepare_for_uvr", lambda path, **_options: path)
    job.manager = preprocessing.PreprocessingManager({"id": "CPU", "type": "CPU", "name": "CPU"})
    monkeypatch.setattr(job.manager, "_init_separator", lambda: None)
    monkeypatch.setattr(job.manager, "_run_isolation_pipeline", job.isolate)
    return job


def test_the_voice_is_on_the_jobs_list_when_the_cancel_is_seen(job):
    """In the server's own process the request's clean-up removes what is on the list."""
    tracked = []
    token = utils.REQUEST_TRACKED_FILES_VAR.set(tracked)

    def go_on():
        if job.written.is_set():
            raise _JobCancelled

    try:
        with pytest.raises(_JobCancelled):
            job.manager.preprocess_audio(str(job.audio), force=True, yield_cb=go_on)
        assert [Path(path).name for path in tracked] == ["film_(Vocals).wav", "film_(Instrumental).wav"]
        utils.cleanup_tracked_files()
    finally:
        utils.REQUEST_TRACKED_FILES_VAR.reset(token)
    assert job.left() == ["film.wav"]


def test_the_worker_process_removes_the_voice_of_a_cancelled_job(job, monkeypatch):
    """There the request closes the stream, and the worker's own thread clears up."""
    aborted = threading.Event()

    class _Abort(threading.Event):
        """The worker's abort flag. The isolation ends once it's set, so the cancel always falls into the gap."""

        def set(self):
            super().set()
            aborted.set()
            job.goes_on.set()

    job.goes_on.clear()
    monkeypatch.setattr(preprocessing_worker, "threading", types.SimpleNamespace(**{**vars(threading), "Event": _Abort}))
    monkeypatch.setattr(preprocessing_worker, "_HEARTBEAT_SEC", 0.01)
    monkeypatch.setitem(getattr(preprocessing_worker, "_MANAGERS"), "test:end", job.manager)
    stream = getattr(preprocessing_worker, "_separate")("test:end", str(job.audio), force=True)
    assert next(stream)["event"] in ("tick", "progress")
    assert job.written.wait(timeout=20)
    stream.close()
    assert aborted.is_set() and job.left() == ["film.wav"]


def test_a_job_that_goes_on_gets_its_voice(job):
    """The voice is the result, and the second stem is gone."""
    voice = job.manager.preprocess_audio(str(job.audio), force=True, yield_cb=lambda: None)
    assert voice == str(job.folder / "film_(Vocals).wav")
    assert job.left() == ["film.wav", "film_(Vocals).wav"]
