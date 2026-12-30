"""A film whose name isn't valid UTF-8, which Linux allows and old copies from other systems have, is transcribed like any other."""

import json
import os
import wave
from unittest import mock

import pytest

from modules.core import config, logging_setup
from modules.monitoring import history_manager

PAGE = {"Referer": "http://testserver/dashboard"}
_ANSWER = {"text": "Hello", "segments": [{"start": 0.0, "end": 1.0, "text": "Hello"}], "language": "en", "video_duration_sec": 2.0}


@pytest.fixture(name="web")
def fixture_web(client, monkeypatch, tmp_path):
    """The server with its engine loaded, an empty history and ``tmp_path`` as its library."""
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path)])
    for route in ("asr", "detect"):
        monkeypatch.setattr(f"modules.api.routes.{route}.model_manager.is_engine_initialized", lambda: True)
    history_manager.clear_history()
    yield client
    history_manager.clear_history()


@pytest.fixture(name="film")
def fixture_film(tmp_path):
    """A film with the single byte 0x80 in its name, as a request names it."""
    path = os.fsencode(tmp_path) + b"/caf\x80.wav"
    with wave.Wave_write(os.fsdecode(path)) as sound:
        sound.setparams((1, 2, 16000, 0, "NONE", ""))
        sound.writeframes(bytes(64000))
    return os.fsdecode(path)


def _post(web, route, **body):
    return web.post(route, data=json.dumps(body), headers={"Content-Type": "application/json"})


@pytest.mark.parametrize(("output", "start"), [("srt", "1\n00:00"), ("json", '{"text"')])
def test_the_film_gets_its_subtitles_and_the_pages_go_on(web, film, output, start):
    """While it runs and after a restart."""
    pages = []

    def transcribe(*_args, **_kwargs):
        pages.append(web.get("/status"))
        return dict(_ANSWER)

    with mock.patch("modules.api.routes.asr.model_manager.run_transcription", transcribe):
        answer = _post(web, "/asr", local_path=film, output=output, language="en")
    history_manager.HISTORY_CACHE = []
    pages.append(web.get("/history", headers=PAGE))
    assert answer.status_code == 200 and answer.data.decode().startswith(start)
    assert [page.status_code for page in pages] == [200, 200]
    assert pages[1].json()[0]["filename"] == "caf?.wav"


@pytest.mark.parametrize("route", ["/asr", "/detect-language", "/v1/audio/transcriptions"])
@pytest.mark.parametrize(
    ("path", "error"),
    [
        ("/tv/\udc80.mkv", "Path not accessible: /tv/?.mkv (Volumes unmapped and no audio data attached)"),
        ("/tv/\ud800.mkv", "The path has a character that no file name can have."),
        ("/tv/\0.mkv", "The path has a character that no file name can have."),
    ],
)
def test_a_path_that_finds_nothing_says_why(web, route, path, error):
    """The request's mistake, so no server error."""
    answer = _post(web, route, local_path=path)
    assert (answer.status_code, answer.json()) == (400, {"error": error})
    assert web.get("/history", headers=PAGE).status_code == 200


def test_the_log_file_has_the_lines_of_such_a_film(web):
    """They were missing, with an error on the console for each."""
    handler = logging_setup.get_file_handler()
    _post(web, "/asr", local_path="/tv/line\udc80.mkv")
    handler.flush()
    with open(handler.baseFilename, encoding="utf-8") as log:
        assert "/tv/line\\udc80.mkv" in log.read()


def test_a_history_with_a_number_json_does_not_know_is_read(web, monkeypatch):
    """An earlier version could save NaN, which kept the page from opening until the history was cleared."""
    entry = {"task_id": "old", "filename": "old.mkv", "request_json": {"initial_prompt": float("nan")}}
    with open(history_manager.HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump([entry], file)
    monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
    answer = web.get("/history", headers=PAGE)
    assert answer.status_code == 200
    assert answer.json()[0]["request_json"]["initial_prompt"] is None
