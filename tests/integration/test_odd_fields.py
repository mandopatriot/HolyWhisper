"""Whatever a request sends in a field, the history keeps something short that can be saved and shown."""

import io
import json
import wave
from unittest import mock

import pytest

from modules.api.support import film_window
from modules.core import config
from modules.inference.pipeline import language_detection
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


@pytest.fixture(name="film")
def fixture_film(web, monkeypatch, tmp_path):
    """Ask for a film in the library. Its engine gives a word whose probability is NaN."""
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path)])
    word = {"start": 0.0, "end": 1.0, "word": "Hello", "probability": float("nan")}
    line = {"id": 0, "start": 0.0, "end": 1.0, "text": "Hello", "words": [word], "confidence": float("nan")}
    result = {"text": "Hello", "segments": [line], "language": "en", "video_duration_sec": 2.0}
    monkeypatch.setattr("modules.api.routes.asr.model_manager.run_transcription", lambda *_args, **_kwargs: dict(result))
    heard = {"detected_language": "en", "language": "en", "confidence": 1.0}
    monkeypatch.setattr(language_detection, "run_voting_detection", lambda *_args, **_kwargs: dict(heard))

    def ask(route, name="film.wav", **body):
        with wave.Wave_write(str(tmp_path / name)) as sound:
            sound.setparams((1, 2, 16000, 0, "NONE", ""))
            sound.writeframes(bytes(64000))
        body = json.dumps({"local_path": str(tmp_path / name)} | body)
        return web.post(route, data=body, headers={"Content-Type": "application/json"})

    return ask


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


@pytest.mark.parametrize("language", [5, True, ["en"], {"code": "en"}])
def test_a_language_that_is_no_text_counts_as_none(film, language):
    """The job failed at the first look at it, with the sound already converted."""
    assert film("/asr", language=language, max_line_width=float("inf"), max_line_count=float("-inf")).status_code == 200


@pytest.mark.parametrize(
    ("route", "body"), [("/asr", {"output": "json"}), ("/v1/audio/transcriptions", {"response_format": "verbose_json"})]
)
def test_a_number_that_is_none_costs_no_answer(web, film, route, body):
    """NaN, as a card that computes wrong can give. The answer was a 500 after the whole film, and so was the history until a restart."""
    answer = film(route, **body)
    assert answer.status_code == 200 and answer.json()["segments"][0]["words"][0]["start"] == 0.0
    assert web.get("/history", headers=PAGE).status_code == 200


def test_a_language_answer_with_such_a_number_arrives(web, film):
    """The number is null."""
    detected = {"detected_language": "en", "language": "en", "confidence": float("nan")}
    with mock.patch("modules.api.routes.detect.language_detection.run_voting_detection", return_value=detected):
        answer = film("/detect-language")
    assert (answer.status_code, answer.json()["confidence"]) == (200, None)
    assert web.get("/history", headers=PAGE).status_code == 200


def test_so_does_the_one_for_a_window():
    """That answer is built before the route's own."""
    cut = film_window.WindowCut("cut.wav")
    cut.answer = {"start_ms": 0, "end_ms": 1000}
    answer = film_window.finish_answer(cut, {"detected_language": "en", "confidence": float("nan")})
    assert json.loads(answer.body) == {"detected_language": "en", "confidence": None, "window": cut.answer}


@pytest.mark.parametrize("name", ["a\nb.wav", "a\rb.wav", "a\x01b.wav", "a\x7fb.wav"])
def test_a_control_character_in_a_name_costs_no_subtitle(film, name):
    """The web server refuses such a header, with the film already transcribed."""
    answer = film("/asr", name=name, output="srt")
    assert answer.status_code == 200
    assert answer.headers["content-disposition"].startswith('attachment; filename="ab.en-ai.srt"')
    assert answer.headers["content-disposition"].isprintable()


def test_plain_values_stay_what_they_are(web):
    """The dashboard shows a switch as a switch and a number as a number."""
    body = {"local_path": "/tv/film.mkv", "word_timestamps": True, "max_line_width": 42}
    web.post("/asr", json=body)
    kept = _saved()[0]["request_json"]
    assert (kept["word_timestamps"], kept["max_line_width"], kept["initial_prompt"]) == (True, 42, None)


@pytest.mark.parametrize("route", ["/asr", "/detect-language"])
def test_a_very_long_path_of_a_window_stays_out_of_the_log(web, caplog, route):
    """Each request wrote all of it. The answer is the one for any film that can't be read."""
    answer = web.post(route, params={"local_path": "/tv/" + "A" * 20_000, "start_ms": 0, "end_ms": 1000})
    assert (answer.status_code, answer.json()) == (404, {"error": "The film can't be read.", "reason": "not_readable"})
    assert max(len(record.getMessage()) for record in caplog.records if not record.name.startswith("httpx")) < 1000
