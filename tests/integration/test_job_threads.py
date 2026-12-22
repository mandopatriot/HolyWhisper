"""A long queue of jobs must not stop the server from answering anything else."""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.api.routes import asr, detect, system

_TRANSCRIPTIONS = (asr, "_perform_transcription_task", "/asr", ({"text": "", "segments": []}, "a.wav", None))
_DETECTIONS = (detect, "_perform_detect_language_task", "/detect-language", ({"language_code": "en"}, None))
_AUDIO = {"audio_file": ("a.wav", b"RIFF" + b"\x00" * 60, "audio/wav")}


@pytest.fixture(name="client")
def _client():
    """The routes on one event loop, as on the real server."""
    app = FastAPI()
    for module in (system, asr, detect):
        app.include_router(module.router)
    with mock.patch.object(asr, "model_manager"), mock.patch.object(detect, "model_manager"), TestClient(app) as client:
        yield client


@pytest.mark.parametrize(
    ("waiting", "other"),
    [(_TRANSCRIPTIONS, _DETECTIONS), (_DETECTIONS, _TRANSCRIPTIONS)],
    ids=["transcriptions-wait", "detections-wait"],
)
def test_a_full_queue_leaves_the_server_responsive(client, waiting, other):
    """45 jobs wait for their turn. Quick requests and the other kind of job still get an answer."""
    module, job, path, result = waiting
    other_module, other_job, other_path, other_result = other
    holding, turn = threading.Semaphore(0), threading.Event()

    def _wait_for_a_turn(*_args, **_kwargs):
        holding.release()
        turn.wait(60)
        return result

    with (
        mock.patch.object(module, job, _wait_for_a_turn),
        mock.patch.object(other_module, other_job, return_value=other_result),
        ThreadPoolExecutor(50) as pool,
    ):
        try:
            jobs = [pool.submit(client.post, path, files=_AUDIO) for _ in range(45)]
            assert all(holding.acquire(timeout=20) for _ in range(40))
            answers = [pool.submit(client.get, url) for url in ("/asr", "/status")]
            answers.append(pool.submit(client.post, other_path, files=_AUDIO))
            assert [answer.result(timeout=20).status_code for answer in answers] == [200, 200, 200]
        finally:
            turn.set()
        assert {done.result(timeout=20).status_code for done in jobs} == {200}
