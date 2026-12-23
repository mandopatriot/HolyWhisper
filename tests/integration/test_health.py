"""GET /health: what Docker's health check reads."""

import inspect
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from modules.api.routes import system
from modules.core import logging_setup, model_provisioning

ROOT = Path(__file__).parents[2]
URL = "http://127.0.0.1:9000/health"


@pytest.fixture(autouse=True)
def _provisioning_state():
    events = (
        model_provisioning.MODEL_READY,
        model_provisioning.PROVISION_COMPLETE,
        model_provisioning.SPEECH_READY,
        model_provisioning.TRANSCRIBED,
    )
    before = [event.is_set() for event in events]
    for event in events:
        event.clear()
    yield
    for event, was_set in zip(events, before):
        (event.set if was_set else event.clear)()


def _health(client):
    response = client.get("/health")
    return response.status_code, json.loads(response.data)


def test_the_server_is_healthy_while_it_downloads_and_after(client):
    """Jobs wait in the queue during the download, so the server does take them."""
    assert _health(client) == (200, {"status": "ok"})
    model_provisioning.MODEL_READY.set()
    model_provisioning.PROVISION_COMPLETE.set()
    assert _health(client) == (200, {"status": "ok"})


def test_a_failed_download_is_unhealthy_until_a_transcription_works(client):
    """The engine fetches missing weights again on its first job, so a failed start can still turn into a working server."""
    model_provisioning.PROVISION_COMPLETE.set()
    assert _health(client) == (503, {"status": "models_unavailable"})
    model_provisioning.TRANSCRIBED.set()
    assert _health(client) == (200, {"status": "ok"})


@pytest.mark.parametrize(
    ("failed", "answer"),
    [
        ("ensure_ct2_whisper", (503, {"status": "models_unavailable"})),
        ("ensure_uvr_model", (200, {"status": "ok"})),
        ("ensure_sung_models", (200, {"status": "ok"})),
    ],
)
def test_only_a_missing_speech_model_is_unhealthy(client, monkeypatch, caplog, failed, answer):
    """A job goes on without vocal isolation or the sound tagger, so a server that lacks one of them works. The log names it."""
    monkeypatch.setattr(model_provisioning.config_sung, "SUNG_LINES", "always")
    for name in ("ensure_ct2_whisper", "ensure_uvr_model", "ensure_sung_models"):
        monkeypatch.setattr(model_provisioning, name, lambda *_args, there=name != failed: there)
    folders = {"MODEL_ID": "/made/up", "UVR_MODEL_DIR": "/made/up", "PERSISTENT_TEMP_DIR": "/made/up", "OV_CACHE_DIR": "/made/up"}
    server = SimpleNamespace(ASR_ENGINE="FASTER-WHISPER", ENABLE_VOCAL_SEPARATION=True, **folders)
    assert model_provisioning.provision_models(server) is False
    assert _health(client) == answer
    assert "Model provisioning failed for " in caplog.text


def test_it_answers_while_every_worker_thread_waits():
    """A waiting transcription holds one of the 40 threads that plain def routes run in, so this one runs on the event loop."""
    assert inspect.iscoroutinefunction(system.health)


def test_it_needs_no_key(client, monkeypatch):
    """Docker's health check has none to send."""
    monkeypatch.setenv("API_KEY", "secret")
    monkeypatch.setenv("ADMIN_API_KEY", "secret")
    assert client.get("/status").status_code == 401
    assert _health(client) == (200, {"status": "ok"})


def test_its_access_log_lines_are_dropped():
    """One line every 30 seconds would fill the log."""
    record = logging.LogRecord("uvicorn.access", logging.INFO, "p", 1, '127.0.0.1 - "GET /health HTTP/1.1" 200', (), None)
    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.INFO)
    try:
        assert logging_setup.WerkzeugStatusFilter().filter(record) is False
    finally:
        root.setLevel(level)


def test_the_images_and_compose_ask_it():
    """Both, since compose replaces the image's own check."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["whisper-pro-asr"]["healthcheck"]["test"][-1] == URL
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.count("HEALTHCHECK") == 1
    assert f'CMD ["wget", "-qO", "/dev/null", "{URL}"]' in dockerfile
