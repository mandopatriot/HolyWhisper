"""POST /system/cleanup leaves an upload alone whose job hasn't started yet."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import anyio
import pytest
from fastapi.testclient import TestClient

from holywhisper import create_app
from modules.api.routes import asr, detect
from modules.core import config, utils

_AUDIO = {"audio_file": ("a.wav", b"RIFF" + b"\x00" * 60, "audio/wav")}
_ADMIN = {"Origin": "http://testserver"}


@pytest.mark.parametrize(
    ("module", "job", "path", "result"),
    [
        (asr, "_perform_transcription_task", "/asr", ({"text": "", "segments": []}, "a.wav", None)),
        (detect, "_perform_detect_language_task", "/detect-language", ({"language_code": "en"}, None)),
    ],
    ids=["transcription", "detection"],
)
def test_cleanup_keeps_an_upload_that_waits_for_a_thread(monkeypatch, tmp_path, *, module, job, path, result):
    """A job is on the list only once it has a thread. 13 hours on, no job on it is as old as the waiting upload."""
    monkeypatch.setattr(config, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(config, "PERSISTENT_TEMP_DIR", str(tmp_path / "disk"))
    monkeypatch.setattr(config, "get_temp_dir", lambda **_kwargs: str(tmp_path))
    monkeypatch.setattr(module.job_threads, "TRANSCRIPTIONS", anyio.CapacityLimiter(1))
    monkeypatch.setattr(module.job_threads, "DETECTIONS", anyio.CapacityLimiter(1))
    started, turn = threading.Semaphore(0), threading.Event()
    uploads_seen = []

    def _wait_for_a_turn(*_args, **_kwargs):
        uploads_seen.append([file for file in utils.get_tracked_files() if tmp_path.joinpath(file).exists()])
        started.release()
        turn.wait(60)
        return result

    with (
        mock.patch.object(module, job, _wait_for_a_turn),
        mock.patch.object(module, "model_manager"),
        TestClient(create_app(testing=True)) as client,
        ThreadPoolExecutor(2) as pool,
    ):
        try:
            jobs = [pool.submit(client.post, path, files=_AUDIO) for _ in range(2)]
            assert started.acquire(timeout=20)
            _wait_for(lambda: len(list(tmp_path.glob("upload_*"))) == 2)
            now = time.time()
            monkeypatch.setattr(time, "time", lambda: now + 13 * 3600)
            assert client.post("/system/cleanup", headers=_ADMIN).status_code == 200
        finally:
            turn.set()
        assert {done.result(timeout=20).status_code for done in jobs} == {200}
    assert [len(files) for files in uploads_seen] == [1, 1], "each job finds its upload"
    assert not list(tmp_path.glob("upload_*"))


def _wait_for(condition) -> None:
    """Until ``condition`` holds, at most 20 s."""
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)
