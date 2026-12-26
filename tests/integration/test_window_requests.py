"""Requests for one window of a library file, through the real routes: the server cuts the film, only the engine is a stand-in."""

import asyncio
import errno
import io
import json
import os
import shutil
import subprocess
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import urlencode

import numpy as np
import pytest

from modules.api.support import film_window, local_path
from modules.core import config, process_exec, utils
from modules.inference import scheduler
from modules.inference.pipeline import language_detection, vad
from modules.inference.runtime import model_manager
from tests.conftest import create_app
from tests.polling_helpers import poll_until

WINDOW = {"start_ms": 1500, "end_ms": 4000, "audio_stream": 1}
UNREADABLE = {"error": "The film can't be read.", "reason": "not_readable"}
NOT_ANSWERING = UNREADABLE | {"reason": "folder_not_answering"}


@pytest.fixture(name="media")
def fixture_media(tmp_path, monkeypatch):
    """An approved library with a ten second film of two tracks, a picture without sound, and files next to it."""
    library = tmp_path / "library"
    library.mkdir()
    (tmp_path / "outside").mkdir()
    tone = ["-f", "lavfi", "-i", "sine=duration=10"]
    picture = ["-f", "lavfi", "-i", "testsrc2=size=64x64:rate=5:duration=2"]
    for output in (
        [*tone, *tone, "-map", "0:a", "-map", "1:a", "-c:a", "flac", library / "Film é.mkv"],
        [*tone, "-t", "2", tmp_path / "outside" / "Film.mkv"],
        [*picture, "-c:v", "mpeg4", library / "silent.mkv"],
    ):
        subprocess.run([str(part) for part in ("ffmpeg", "-loglevel", "error", *output)], check=True)
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(library)])
    return library


@pytest.fixture(name="server")
def fixture_server(client, monkeypatch, tmp_path):
    """The whole service with an engine that says one line and notes what it was given. ``ask`` sends no body, as the plugin does."""
    state = SimpleNamespace(client=client, heard=[], tasks=[], temp=tmp_path / "temp")
    state.temp.mkdir()

    def _transcribe(audio, **_):
        state.heard.append(utils.get_audio_duration(audio))
        state.tasks.extend(client.get("/status").json()["tasks"])
        line = SimpleNamespace(start=0.5, end=1.5, text="Guten Morgen.", words=None)
        return iter([line]), SimpleNamespace(language="de", language_probability=1.0, duration=state.heard[-1])

    monkeypatch.setattr(config, "HARDWARE_UNITS", [{"type": "CPU", "id": "CPU", "name": "Host CPU"}])
    monkeypatch.setattr(config, "TEMP_DIR", str(state.temp))
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    monkeypatch.setattr(model_manager, "_build_engine", lambda *_: SimpleNamespace(transcribe=_transcribe))
    monkeypatch.setattr(model_manager, "_isolate_vocals_if_needed", lambda audio, *_: audio)
    scheduler.STATE.engine_initialized = True
    state.ask = lambda path, route="/asr", **query: client.post(route, params={"language": "de", "local_path": str(path)} | query)
    return state


def test_a_window_is_transcribed_and_named_in_the_answer(server, media):
    """The four parameters alone, without a body or a Content-Type. The answer's length is the window's."""
    film = media / "Film é.mkv"
    answer = server.ask(film, output="json", **WINDOW)
    window = WINDOW | {"file_size": film.stat().st_size}
    assert (answer.status_code, answer.json()["window"], answer.json()["video_duration_sec"]) == (200, window, 2.5)
    assert answer.headers["x-window"] == json.dumps(window)
    assert answer.headers["x-window"].isascii()
    assert server.heard == [2.5]
    assert not list(server.temp.iterdir())


def test_status_shows_the_films_name_and_the_windows_length(server, media):
    """The plugin finds its own job by them. The name has no folders."""
    server.ask(media / "Film é.mkv", **WINDOW)
    assert [(task["filename"], task["video_duration"]) for task in server.tasks] == [("Film é.mkv", 2.5)]


def test_status_says_that_windows_can_be_asked_for(client):
    """Right after the version, as a client may read only the start of a long answer. Without it the client uploads."""
    status = client.get("/status").json()
    assert list(status)[:2] == ["version", "features"]
    assert status["features"] == ["path_window"]


@pytest.mark.parametrize("output", ["srt", "vtt", "txt", "tsv"])
def test_a_subtitle_has_the_window_in_its_header(server, media, output):
    """The text itself is the same as without a window, and it's named after the film."""
    whole = server.ask(media / "Film é.mkv", output=output)
    window = server.ask(media / "Film é.mkv", output=output, start_ms=0, end_ms=99999)
    assert window.data == whole.data
    end_ms = json.loads(window.headers["x-window"])["end_ms"]
    assert 10000 <= end_ms <= 10100
    assert window.headers["content-disposition"] == whole.headers["content-disposition"]
    assert "Film%20%C3%A9.de-ai" in window.headers["content-disposition"]


#: The decoder ends the line at 1.5 s, and the layout keeps it up 0.3 s longer (SUBTITLE_READABILITY, hold).
SRT = b"1\n00:00:00,500 --> 00:00:01,800\nGuten Morgen.\n"


@pytest.mark.parametrize("query", [{}, {"audio_stream": "1"}, {"audio_stream": "x"}])
def test_a_request_without_a_window_gives_the_same_bytes_as_before(server, media, query):
    """Path or upload: the whole film, and nothing about a window. audio_stream alone asks for none, nor does a form field."""
    headers = {"content-length": str(len(SRT)), "content-type": "text/plain; charset=utf-8"}
    name = "attachment; filename=\"Film .de-ai.srt\"; filename*=UTF-8''Film%20%C3%A9.de-ai.srt"
    answer = server.ask(media / "Film é.mkv", **query)
    assert (answer.status_code, answer.data, dict(answer.headers)) == (200, SRT, headers | {"content-disposition": name})
    upload = {"audio_file": (io.BytesIO((media / "Film é.mkv").read_bytes()), "Film.mkv"), "start_ms": "0", "end_ms": "1000"}
    answer = server.client.post("/asr", params={"language": "de"} | query, data=upload)
    assert (answer.status_code, answer.data) == (200, SRT)
    assert set(answer.headers) == {"content-length", "content-type", "content-disposition"}
    assert all(10 <= seconds < 10.1 for seconds in server.heard)


@pytest.fixture(name="two_tones")
def fixture_two_tones(media, monkeypatch):
    """A film whose first track has a deep tone and whose second has a high one, and an engine that takes them for languages.

    The film's samples are put together for real. The step from there to the engine needs packages the test image lacks.
    """
    film = media / "Tones.mkv"
    tones = [part for pitch in (300, 1200) for part in ("-f", "lavfi", "-i", f"sine={pitch}:duration=10")]
    subprocess.run(["ffmpeg", "-loglevel", "error", *tones, "-map", "0:a", "-map", "1:a", "-c:a", "flac", film], check=True)

    def _detect(_model, path, _samples):
        with wave.open(path, "rb") as wav:
            sound = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")[:: wav.getnchannels()]
            sound = np.trim_zeros(sound)  # the sample is filled up to 30 s
            pitch = np.count_nonzero(np.diff(np.signbit(sound))) * wav.getframerate() / len(sound) / 2
        language = "de" if pitch < 600 else "fr"
        return [{"confidence": 0.9, "all_probabilities": {language: 0.9}}]

    monkeypatch.setattr(config, "ENABLE_LD_PREPROCESSING", False)
    monkeypatch.setattr(model_manager, "run_batch_language_detection_direct", _detect)
    return film


@pytest.mark.parametrize("route", ["/detect-language", "/detectlang"])
def test_the_language_of_a_window_is_the_wanted_tracks(server, two_tones, route):
    """The answer names the window like a transcription's, and the job is the window's."""
    window = WINDOW | {"file_size": two_tones.stat().st_size}
    with mock.patch.object(model_manager, "update_task_metadata", wraps=model_manager.update_task_metadata) as noted:
        answer = server.ask(two_tones, route, **WINDOW)
    assert (answer.status_code, answer.json()["detected_language"], answer.json()["window"]) == (200, "fr", window)
    assert answer.headers["x-window"] == json.dumps(window)
    assert server.ask(two_tones, route, **WINDOW | {"audio_stream": 0}).json()["detected_language"] == "de"
    assert {call.kwargs["video_duration"] for call in noted.call_args_list if "video_duration" in call.kwargs} == {2.5}
    assert not list(server.temp.iterdir())


def test_a_window_without_speech_is_named_too(server, media, monkeypatch):
    """The answer is still one for this window."""
    monkeypatch.setattr(config, "ENABLE_LD_PREPROCESSING", False)
    monkeypatch.setattr(vad, "decode_audio", lambda *_, **__: bytes(40000))
    monkeypatch.setattr(vad, "get_speech_timestamps", lambda *_, **__: [])
    answer = server.ask(media / "Film é.mkv", "/detect-language", **WINDOW).json()
    assert (answer["detected_language"], answer["confidence"]) == ("und", 0.0)
    assert answer["window"] == WINDOW | {"file_size": (media / "Film é.mkv").stat().st_size}


def test_a_detection_that_fails_names_no_window(server, two_tones, monkeypatch):
    """The window was read, but there is no answer for it."""
    monkeypatch.setattr(language_detection, "run_voting_detection", mock.Mock(side_effect=RuntimeError("broken")))
    answer = server.ask(two_tones, "/detect-language", **WINDOW)
    assert (answer.status_code, set(answer.json())) == (500, {"error"})
    assert "x-window" not in answer.headers


@pytest.mark.parametrize("query", [{}, {"audio_stream": "1"}, {"audio_stream": "x"}])
def test_a_detection_without_a_window_is_the_whole_films(server, two_tones, query):
    """As before: audio_stream alone asks for no window, and the answer has nothing about one."""
    answer = server.ask(two_tones, "/detect-language", **query)
    assert (answer.status_code, answer.json()["detected_language"], "window" in answer.json()) == (200, "de", False)
    assert set(answer.headers) == {"content-length", "content-type"}


def test_detections_of_two_tracks_never_share_an_answer(server, two_tones, monkeypatch):
    """Requests for one film that come together share a run. Two windows don't: each waits here until both are being worked on."""
    both, run = threading.Barrier(2), language_detection.run_voting_detection

    def _together(*args):
        both.wait(20)
        return run(*args)

    monkeypatch.setattr(config, "ENABLE_LD_REQUEST_COALESCING", True)
    monkeypatch.setattr(language_detection, "run_voting_detection", _together)
    with ThreadPoolExecutor() as pool:
        asked = [pool.submit(server.ask, two_tones, "/detect-language", **WINDOW | {"audio_stream": track}) for track in (0, 1)]
    assert [answer.result().json()["detected_language"] for answer in asked] == ["de", "fr"]


@pytest.mark.parametrize(
    ("query", "refusal"),
    [
        ({"local_path": "gone.mkv"}, (404, UNREADABLE)),
        ({"start_ms": "x"}, (400, {"error": "start_ms must be a whole number, 0 or more."})),
        ({"audio_stream": 2}, (422, {"error": "The film has no audio track 2."})),
    ],
)
def test_a_detection_refuses_a_window_as_a_transcription_does(server, media, query, refusal):
    """With the reason, and never with the language of the upload next to it."""
    params = {"local_path": str(media / "Film é.mkv")} | WINDOW | query
    for route in ("/asr", "/detect-language"):
        form = {"audio_file": (io.BytesIO((media / "Film é.mkv").read_bytes()), "Film.mkv")}
        answer = server.client.post(route, params=params, data=form)
        assert (answer.status_code, answer.json()) == refusal
        assert "x-window" not in answer.headers


@pytest.mark.usefixtures("disk")
def test_a_detection_gives_up_a_folder_that_hangs(server, media, monkeypatch):
    """The reason tells the client to come back later."""
    monkeypatch.setattr(film_window.os.path, "isfile", lambda _: True)
    os.mkfifo(media / "pipe.mkv")
    answer = server.ask(media / "pipe.mkv", "/detect-language", **WINDOW)
    assert (answer.status_code, answer.json()) == (404, NOT_ANSWERING)


def test_a_window_never_falls_back_to_an_upload_or_video_file(server, media):
    """With a film the server could use next to the path it can't read, the answer is still the refusal."""
    film = (media / "Film é.mkv").read_bytes()
    query = {"local_path": str(media / "gone.mkv"), "video_file": str(media / "Film é.mkv")} | WINDOW
    form = {"audio_file": (io.BytesIO(film), "Film.mkv"), "video_file": query["video_file"]}
    answer = server.client.post("/asr", params=query, data=form)
    assert (answer.status_code, answer.json(), server.heard) == (404, UNREADABLE, [])


def test_every_refused_path_gets_the_same_answer(server, media, tmp_path):
    """Missing or not allowed, a folder, no film: status, body and headers are the same, so none tells what is there."""
    outside = tmp_path / "outside"
    (media / "link.mkv").symlink_to(outside / "Film.mkv")
    (media / "dead link.mkv").symlink_to(outside / "gone.mkv")
    (media / "folder link").symlink_to(outside)
    (media / "notes.mkv").write_text("no film")
    (media / "empty.mkv").touch()
    os.mkfifo(media / "pipe.mkv")
    refused = {
        "missing": media / "gone.mkv",
        "outside": outside / "Film.mkv",
        "missing outside": outside / "gone.mkv",
        "a link out": media / "link.mkv",
        "a link to nothing outside": media / "dead link.mkv",
        "through a linked folder": f"{media}/folder link/Film.mkv",
        "missing through a linked folder": f"{media}/folder link/gone.mkv",
        "out by ..": f"{media}/../outside/Film.mkv",
        "missing out by ..": f"{media}/../outside/gone.mkv",
        "the system's": "/etc/passwd",
        "a relative path": "library/Film.mkv",
        "a folder": media,
        "no film": media / "notes.mkv",
        "an empty file": media / "empty.mkv",
        "a pipe": media / "pipe.mkv",
        "a null byte": f"{media}/Film\0.mkv",
        "a null byte outside": f"{outside}/Film\0.mkv",
    }
    answers = {name: server.ask(path, **WINDOW) for name, path in refused.items()}
    seen = {name: (answer.status_code, answer.data, dict(answer.headers)) for name, answer in answers.items()}
    body = json.dumps(UNREADABLE, separators=(",", ":")).encode()
    same = (404, body, {"content-type": "application/json", "content-length": str(len(body))})
    assert seen == dict.fromkeys(refused, same)
    assert not server.tasks and not scheduler.STATE.task_registry


@pytest.mark.parametrize(
    ("query", "status", "message"),
    [
        ({"end_ms": "x"}, 400, "end_ms must be a whole number, 0 or more."),
        ({"start_ms": 20000, "end_ms": 30000}, 400, "start_ms is past the end of the film."),
        ({"audio_stream": 2}, 422, "The film has no audio track 2."),
        ({"local_path": ""}, 400, "A window needs local_path in the query."),
    ],
)
def test_a_window_that_cannot_be_served_is_refused(server, media, query, status, message):
    """400 for the numbers and 422 for the track, before there is a job."""
    answer = server.ask(media / "Film é.mkv", **(WINDOW | query))
    assert (answer.status_code, answer.json(), server.heard) == (status, {"error": message}, [])
    assert "x-window" not in answer.headers


def test_a_film_without_sound_has_no_track(server, media):
    """Not even the first one, which is the default."""
    assert server.ask(media / "silent.mkv", start_ms=0, end_ms=1000).status_code == 422


@pytest.fixture(name="disk")
def fixture_disk(media, tmp_path, monkeypatch):
    """A healthy approved folder with a film in it, next to the library and its mount ``nas``, which is approved by itself."""
    (tmp_path / "disk").mkdir()
    (media / "nas").mkdir()
    monkeypatch.setattr(config, "APPROVED_ROOTS", [f"{media}/", str(media / "nas"), str(tmp_path / "disk")])
    for module in (film_window, local_path):
        monkeypatch.setattr(module, "_PATIENCE_SEC", 1.0)
    return shutil.copy(media / "Film é.mkv", tmp_path / "disk")


@pytest.fixture(name="hangs")
def fixture_hangs(disk, tmp_path, monkeypatch):
    """The mount ``nas`` and a folder outside hang: touching them opens a pipe nobody writes to, which blocks for real."""
    state = SimpleNamespace(disk=disk, touched=[], answer=lambda: opened.append(os.open(pipe, os.O_RDWR | os.O_NONBLOCK)))
    opened: list[int] = []
    folders = [tmp_path / "library" / "nas", tmp_path / "outside" / "nas"]
    folders[1].mkdir()
    pipe, lstat = tmp_path / "pipe", os.lstat
    os.mkfifo(pipe)

    def _lstat(path, **kwargs):
        if os.fsdecode(path).startswith(tuple(map(str, folders))):
            state.touched.append(path)
            with open(pipe, "rb"):
                pass
        return lstat(path, **kwargs)

    monkeypatch.setattr(os, "lstat", _lstat)
    yield state
    state.answer()  # so no thread stays behind
    for descriptor in opened:
        os.close(descriptor)


@pytest.mark.parametrize(
    ("folder", "body"),
    [
        ("library/nas", NOT_ANSWERING),
        ("outside/in", NOT_ANSWERING),
        ("outside/nas", UNREADABLE),
        ("library/out", UNREADABLE),
        ("library/../outside/nas", UNREADABLE),
    ],
)
def test_a_folder_that_hangs_is_given_up(server, media, hangs, folder, body):
    """The answer comes without waiting for the read, and the next ones from that folder at once, without another read.

    It names the reason for an approved folder only, wherever the path itself starts. Other approved folders are served, also
    the one that holds the link.
    """
    outside = media.parent / "outside"
    (outside / "in").symlink_to(media / "nas")
    (media / "out").symlink_to(outside / "nas")
    answers = [server.ask(f"{media.parent}/{folder}/{film}", **WINDOW) for film in ("Film.mkv", "Film.mkv", "Season 2/Film.mkv")]
    assert [(answer.status_code, answer.json()) for answer in answers] == [(404, body)] * 3
    assert len(hangs.touched) == 1
    assert [server.ask(film, **WINDOW).status_code for film in (hangs.disk, media / "Film é.mkv")] == [200, 200]
    assert len(server.tasks) == 2


def test_a_mount_above_the_approved_folder_hangs(server, media, hangs, monkeypatch):
    """It's the approved folder that doesn't answer, as nothing in it can be reached."""
    monkeypatch.setattr(config, "APPROVED_ROOTS", [f"{media}/nas/films/"])
    assert server.ask(media / "nas" / "films" / "Film.mkv", **WINDOW).json() == NOT_ANSWERING
    assert hangs.touched == [str(media / "nas" / "films" / "Film.mkv")]


def test_a_folder_that_answers_again_is_served(server, media, hangs):
    """Once the read returns, so do the folder's windows."""
    film = media / "nas" / "Film.mkv"
    film.write_bytes((media / "Film é.mkv").read_bytes())
    assert server.ask(film, **WINDOW).json() == NOT_ANSWERING
    hangs.answer()
    assert poll_until(lambda: server.ask(film, **WINDOW).status_code == 200)


@pytest.mark.usefixtures("disk")
def test_a_probe_that_hangs_is_ended(server, media, monkeypatch):
    """ffprobe itself waits for the pipe. It's stopped, and the answer is the same refusal."""
    monkeypatch.setattr(film_window.os.path, "isfile", lambda _: True)
    os.mkfifo(media / "pipe.mkv")
    answer = server.ask(media / "pipe.mkv", **WINDOW)
    assert (answer.status_code, answer.json()) == (404, NOT_ANSWERING)


@pytest.mark.usefixtures("disk")
def test_a_slow_folder_that_gets_on_is_waited_for(server, media, monkeypatch):
    """The patience counts from the last sign of progress: an answer from ffprobe, or any step of the cut, however small."""
    run_capture, run_stream = process_exec.run_capture, process_exec.run_stream

    def _slow_probe(*args, **kwargs):
        time.sleep(0.6)
        return run_capture(*args, **kwargs)

    def _slow_cut(command, timeout, on_line):
        for step in range(5):
            time.sleep(0.3)
            on_line(f"out_time_ms={step}\n")
        return run_stream(command, timeout, on_line)

    monkeypatch.setattr(process_exec, "run_capture", _slow_probe)
    assert server.ask(media / "Film é.mkv", **WINDOW).status_code == 200
    monkeypatch.setattr(process_exec, "run_capture", run_capture)
    monkeypatch.setattr(process_exec, "run_stream", _slow_cut)
    assert server.ask(media / "Film é.mkv", **WINDOW).status_code == 200


def test_a_cut_that_stops_is_given_up(server, media, disk, monkeypatch):
    """ffmpeg goes on naming the place it's at. A cut given up on ends itself, and its file goes.

    Until then its folder's windows are refused at once, and those of the other folders are served.
    """
    run_stream, ended, answers_again, cuts = process_exec.run_stream, threading.Event(), threading.Event(), []

    def _stuck(command, timeout, on_line):
        if str(media) not in " ".join(command):
            return run_stream(command, timeout, on_line)
        cuts.append(command)
        try:
            while not answers_again.wait(0.1):
                on_line("out_time_ms=5\n")
            return run_stream(command, timeout, on_line)
        finally:
            ended.set()

    monkeypatch.setattr(process_exec, "run_stream", _stuck)
    films = [media / season / "Film é.mkv" for season in ("Season 1", "Season 2", "Season 3")]
    for film in films:
        film.parent.mkdir()
        shutil.copy(disk, film)
    answers = [server.ask(film, **WINDOW) for film in films]
    assert [(answer.status_code, answer.json()) for answer in answers] == [(404, NOT_ANSWERING)] * 3
    assert len(cuts) == 1
    assert server.ask(disk, **WINDOW).status_code == 200
    answers_again.set()
    assert ended.wait(20)
    assert poll_until(lambda: not list(server.temp.iterdir()))


@pytest.mark.usefixtures("server")
def test_a_client_that_leaves_ends_the_cut(media, monkeypatch):
    """Its next step is the last, so its place is free for another window.

    The app is called as the web server calls it, with the middleware, which loses the client's leaving for whoever only peeks for it.
    """
    steps, answer, query = [], [], urlencode({"local_path": media / "Film é.mkv", "start_ms": 0, "end_ms": 4000})
    arrived = [{"type": "http.request", "body": b"", "more_body": False}]

    def _long(_command, _timeout, on_line):
        for step in range(50):
            steps.append(step)
            on_line(f"out_time_ms={step}\n")
            time.sleep(0.1)

    async def _receive():
        while not arrived and not steps:
            await asyncio.sleep(0.01)
        return arrived.pop() if arrived else {"type": "http.disconnect"}

    async def _send(message):
        answer.append(message)

    monkeypatch.setattr(process_exec, "run_stream", _long)
    scope = {"type": "http", "method": "POST", "path": "/asr", "query_string": query.encode(), "headers": [(b"host", b"testserver")]}
    scope |= {"client": ("127.0.0.1", 1), "server": ("testserver", 80), "scheme": "http"}
    asyncio.run(create_app(testing=True)(scope, _receive, _send))
    assert answer[0]["status"] == 499
    time.sleep(0.3)
    assert len(steps) < 5
    assert not os.listdir(config.TEMP_DIR)


@pytest.mark.parametrize(
    ("reason", "refusal"),
    [("Input/output error", NOT_ANSWERING), ("Stale file handle", NOT_ANSWERING), ("Invalid data found when processing input", None)],
)
def test_a_read_error_halfway_refuses_the_window(server, media, monkeypatch, reason, refusal):
    """ffmpeg takes it for the film's end, fills the rest with silence and exits with 0. A damaged film is served, as before."""
    run_stream = process_exec.run_stream

    def _failing(command, timeout, on_line):
        run_stream(command, timeout, on_line)
        on_line(f"[in#0/matroska,webm @ 0x5566a09b8c80] Error during demuxing: {reason}\n")
        return 0

    monkeypatch.setattr(process_exec, "run_stream", _failing)
    answer = server.ask(media / "Film é.mkv", output="json", **WINDOW)
    assert answer.status_code == (404 if refusal else 200)
    assert answer.json() == (refusal or answer.json())
    assert len(server.heard) == (refusal is None)
    assert not list(server.temp.iterdir())


@pytest.mark.parametrize("swap", ["a better copy", "a link out of the library"])
def test_a_film_replaced_during_the_cut_is_refused(server, media, monkeypatch, swap):
    """The sound may be the new file's, and the answer would name the old one's size. A link's target has the film's size and time."""
    run_stream, film, other = process_exec.run_stream, media / "Film é.mkv", media.parent / "outside" / "other.mkv"
    shutil.copy2(film, other)

    def _swapped(command, timeout, on_line):
        run_stream(command, timeout, on_line)
        if swap == "a better copy":
            other.write_bytes(film.read_bytes() + b"more")
            other.replace(film)
        else:
            film.unlink()
            film.symlink_to(other)
        return 0

    monkeypatch.setattr(process_exec, "run_stream", _swapped)
    answer = server.ask(film, **WINDOW)
    assert (answer.status_code, answer.json(), server.heard) == (404, UNREADABLE, [])
    assert not list(server.temp.iterdir())


def test_a_window_is_named_as_the_client_asked(server, media):
    """After the link, not after the film it leads to."""
    (media / "Link.mkv").symlink_to(media / "Film é.mkv")
    answer = server.ask(media / "Link.mkv", **WINDOW)
    assert "Link.de-ai" in answer.headers["content-disposition"]
    assert [task["filename"] for task in server.tasks] == ["Link.mkv"]


def test_a_film_ffmpeg_cannot_cut_is_refused(server, media, monkeypatch):
    """With the answer an upload ffmpeg can't convert gets, and no file stays."""
    monkeypatch.setattr(process_exec, "run_stream", mock.Mock(side_effect=process_exec.CommandExecutionError(["ffmpeg"], 1)))
    answer = server.ask(media / "Film é.mkv", **WINDOW)
    assert (answer.status_code, answer.json()) == (400, {"error": "FFmpeg conversion failed - invalid media format"})
    assert not list(server.temp.iterdir())


def test_a_cut_that_takes_far_too_long_is_not_the_films_fault(server, media, monkeypatch):
    """It got on all the time, as from a slow cloud drive. A later try can work."""
    monkeypatch.setattr(process_exec, "run_stream", mock.Mock(side_effect=process_exec.CommandTimeoutError("Command timed out")))
    answer = server.ask(media / "Film é.mkv", **WINDOW)
    assert (answer.status_code, answer.json()) == (404, NOT_ANSWERING)
    assert not list(server.temp.iterdir())


@pytest.mark.parametrize("command", ["stat", "ffprobe"])
@pytest.mark.usefixtures("disk")
def test_a_read_error_before_the_cut_is_the_folders(server, media, monkeypatch, command):
    """A share that went down before the request. "Not readable" would tell the client that its path is wrong."""
    stat, film = os.stat, media / "Film é.mkv"

    def _down(path, *args, **kwargs):
        if os.fspath(path) == str(film):
            raise OSError(errno.EHOSTDOWN, os.strerror(errno.EHOSTDOWN))
        return stat(path, *args, **kwargs)

    if command == "stat":
        monkeypatch.setattr(os, "stat", _down)
    else:
        failed = process_exec.CommandResult(1, "", f"{film}: {os.strerror(errno.EIO)}\n")
        monkeypatch.setattr(process_exec, "run_capture", lambda *_args, **_kwargs: failed)
    answer = server.ask(film, **WINDOW)
    assert (answer.status_code, answer.json()) == (404, NOT_ANSWERING)


def test_a_full_ram_folder_sends_the_cut_to_the_disk(server, media, monkeypatch, tmp_path):
    """As for a whole film. The half file doesn't stay in memory."""
    disk, run_stream, folders = tmp_path / "persistent", process_exec.run_stream, []
    disk.mkdir()

    def _run(command, timeout, on_line):
        folders.append(os.path.dirname(command[-1]))
        if folders[-1] == str(server.temp):
            on_line(f"[out#0/wav @ 0x5dc2] Error writing trailer: {os.strerror(errno.ENOSPC)}\n")
            raise process_exec.CommandExecutionError(command, 228)
        return run_stream(command, timeout, on_line)

    monkeypatch.setattr(config, "PERSISTENT_TEMP_DIR", str(disk))
    monkeypatch.setattr(process_exec, "run_stream", _run)
    assert server.ask(media / "Film é.mkv", **WINDOW).status_code == 200
    assert folders[:2] == [str(server.temp), str(disk)]  # the job's own conversion comes after them
    assert not [*server.temp.iterdir(), *disk.iterdir()]


@pytest.mark.parametrize("route", ["/asr", "/detect-language"])
def test_a_full_temp_folder_is_not_the_films_fault(server, media, monkeypatch, route):
    """ffmpeg writes to a device that is always full. A 400 would tell the client to give the film up."""

    def _full(path):
        Path(path).unlink()
        Path(path).symlink_to("/dev/full")
        return path

    monkeypatch.setattr(film_window.utils, "track_file", _full)
    answer = server.ask(media / "Film é.mkv", route, **WINDOW)
    assert (answer.status_code, answer.json()) == (503, {"error": "The server's temp folder is full.", "reason": "no_temp_space"})
    assert (server.heard, list(server.temp.iterdir())) == ([], [])


def test_the_cut_is_full_band_pcm(media):
    """Mono as the film's track is, at 48 kHz, so vocal isolation gets the full band."""
    with wave.open(film_window.cut(str(media / "Film é.mkv"), film_window.PathWindow(0, 1000)), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 1, 2)
