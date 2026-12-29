"""One request without a key can't fill the history: an open dashboard fetches it every 2 seconds."""

import io
import json

import pytest

from modules.monitoring import history_manager

LONG = "A" * 3_000_000
_JOBS = ["/asr", "/detect-language", "/v1/audio/transcriptions"]


@pytest.fixture(name="kept")
def fixture_kept(client, monkeypatch):
    """How many characters a request leaves in the history."""
    monkeypatch.setattr("modules.api.routes.asr.model_manager.is_engine_initialized", lambda: True)
    monkeypatch.setattr("modules.api.routes.detect.model_manager.is_engine_initialized", lambda: True)
    history_manager.clear_history()
    return lambda: len(json.dumps(history_manager.get_history()))


@pytest.mark.parametrize("route", _JOBS)
@pytest.mark.parametrize("field", ["local_path", "file_path", "original_path", "file", "audio_file"])
def test_a_path_no_file_can_have_starts_no_job(client, kept, route, field):
    """Linux ends a path at 4,096 characters. The answer doesn't repeat it."""
    before = kept()
    answer = client.post(route, json={field: f"/tv/{LONG[:900_000]}"})
    assert answer.status_code == 400
    assert answer.json() == {"error": "The path is longer than 4096 characters."}
    assert kept() == before


@pytest.mark.parametrize("route", _JOBS)
def test_text_over_the_limit_leaves_nothing(client, kept, route):
    """Over 1 MB nobody looks at the path any more: the request is refused before a route has it."""
    before = kept()
    answer = client.post(route, json={"local_path": f"/tv/{LONG}"})
    assert answer.status_code == 413
    assert answer.json()["reason"] == "too_large"
    assert kept() == before


@pytest.mark.parametrize("route", _JOBS)
@pytest.mark.parametrize("field", ["video_file", "language", "task", "initial_prompt", "encode", "model", "output", "response_format"])
def test_any_other_field_leaves_little(client, kept, route, field):
    """With an upload that isn't a film, so the job fails."""
    client.post(route, params={}, data={"audio_file": (io.BytesIO(b"no film"), "a.mkv"), field: LONG[:900_000]})
    assert kept() < 60_000


@pytest.mark.parametrize("route", _JOBS)
def test_the_programs_name_is_cut(client, kept, route):
    """The User-Agent, which a program can fill with anything."""
    client.post(route, data={"audio_file": (io.BytesIO(b"no film"), "a.mkv")}, headers={"User-Agent": f"Bazarr {LONG[:900_000]}"})
    callers = [entry["caller_info"] for entry in history_manager.get_history()]
    assert callers and all(caller["user_agent"] == "Bazarr " + "A" * 493 for caller in callers)
    assert kept() < 60_000


@pytest.mark.parametrize("route", _JOBS)
def test_the_uploads_name_is_cut(client, kept, route):
    """It's only shown."""
    client.post(route, data={"audio_file": (io.BytesIO(b"no film"), LONG[:900_000] + ".mkv")})
    assert kept() < 60_000
