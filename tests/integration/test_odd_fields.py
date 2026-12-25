"""Whatever a request sends in a field, the history keeps something short that can be saved and shown."""

import io
import json

import pytest

from modules.monitoring import history_manager

PAGE = {"Referer": "http://testserver/dashboard"}
_JOBS = ["/asr", "/detect-language", "/v1/audio/transcriptions"]
_ODD = {
    "a file": None,
    "a list": ["A" * 900_000],
    "an object": {"a": {"b": "A" * 900_000}},
    "not a number": float("nan"),
    "half a character": "\ud800",
}


@pytest.fixture(name="web")
def fixture_web(client, monkeypatch):
    """The server with its engine loaded and an empty history."""
    for route in ("asr", "detect"):
        monkeypatch.setattr(f"modules.api.routes.{route}.model_manager.is_engine_initialized", lambda: True)
    history_manager.clear_history()
    yield client
    history_manager.clear_history()


def _saved():
    with open(history_manager.HISTORY_FILE, encoding="utf-8") as file:
        return json.load(file)


@pytest.mark.parametrize("route", _JOBS)
def test_a_field_sent_as_a_file_does_not_stop_the_history(web, route):
    """curl -F "initial_prompt=@prompt.txt". The upload is no film, so each job fails."""
    prompt = (io.BytesIO(b"names"), "prompt.txt")
    web.post(route, data={"audio_file": (io.BytesIO(b"no film"), "odd.mkv"), "initial_prompt": prompt})
    web.post(route, data={"audio_file": (io.BytesIO(b"no film"), "next.mkv")})
    assert [entry["filename"] for entry in _saved()] == ["next.mkv", "odd.mkv"]
    assert web.get("/history", headers=PAGE).status_code == 200


@pytest.mark.parametrize("route", _JOBS)
@pytest.mark.parametrize("odd", [name for name, value in _ODD.items() if value is not None])
def test_an_odd_value_in_a_json_request_stays_short_and_readable(web, route, odd):
    """In the memory and after a restart."""
    body = json.dumps({"local_path": "/tv/film.mkv", "initial_prompt": _ODD[odd]})
    web.post(route, data=body, headers={"Content-Type": "application/json"})
    history_manager.HISTORY_CACHE = []
    answer = web.get("/history", headers=PAGE)
    assert answer.status_code == 200 and len(answer.json()) == 1
    assert len(json.dumps(answer.json())) < 10_000


def test_plain_values_stay_what_they_are(web):
    """The dashboard shows a switch as a switch and a number as a number."""
    body = {"local_path": "/tv/film.mkv", "word_timestamps": True, "max_line_width": 42}
    web.post("/asr", json=body)
    kept = _saved()[0]["request_json"]
    assert (kept["word_timestamps"], kept["max_line_width"], kept["initial_prompt"]) == (True, 42, None)
