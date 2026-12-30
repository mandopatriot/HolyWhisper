"""One approved folder that hangs, like a hard NFS mount whose NAS is off: reading it gives no error, just no answer."""

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest
from anyio.from_thread import start_blocking_portal
from fastapi.testclient import TestClient

from modules.api.support import local_path, source_resolution
from modules.core import config, utils
from tests.conftest import create_app


@pytest.fixture(name="folders")
def _folders(tmp_path, monkeypatch):
    """The approved folders ``nas``, which hangs, and ``disk``, with a film in each."""
    for name in ("nas", "disk"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "film.mkv").write_bytes(b"film")
    back, asking, lstat = threading.Event(), [], os.lstat

    def hang(path, *args, **kwargs):
        if os.fsdecode(path).startswith(str(tmp_path / "nas")):
            asking.append(threading.current_thread())
            back.wait(3)
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path / "nas"), str(tmp_path / "disk")])
    monkeypatch.setattr(os, "lstat", hang)
    monkeypatch.setattr(local_path, "_PATIENCE_SEC", 1.0)
    yield tmp_path, asking
    back.set()


def _asr(root, folder, field="local_path", **options):
    """A request for the film in ``folder``."""
    return "POST", f"/asr?{field}={root}/{folder}/film.mkv", options


def _answers(*requests):
    """The answers to requests that one server, with one event loop, gets one right after the other, and the seconds each took."""

    def _send(request):
        start = time.monotonic()
        answer = web.request(*request[:2], **request[2])
        return answer, time.monotonic() - start

    web = TestClient(create_app(testing=True))
    ready = mock.patch("modules.api.routes.asr.model_manager.is_engine_initialized", return_value=True)
    with ready, start_blocking_portal() as web.portal, ThreadPoolExecutor(len(requests)) as clients:
        waiting = []
        for request in requests:
            waiting.append(clients.submit(_send, request))
            time.sleep(0.02)
        return [answer.result() for answer in waiting]


def test_the_server_goes_on_answering(folders):
    """/health answers at once, however many requests wait for the folder."""
    detect = ("POST", f"/detect-language?local_path={folders[0]}/nas/film.mkv", {})
    *waiting, (health, seconds) = _answers(_asr(folders[0], "nas"), detect, ("GET", "/health", {}))
    assert health.status_code == 200 and seconds < 2
    assert [answer.status_code for answer, _ in waiting] == [503, 503]


def test_a_folder_that_hangs_holds_one_thread(folders):
    """Fifty requests for it: each is told why, and a film in another folder is found at once."""
    root, asking = folders
    transcribed = mock.patch("modules.api.routes.asr.routes_utils.get_clean_wav_or_error", return_value=(None, ("found", 418)))
    with transcribed:
        *refused, (found, seconds) = _answers(*[_asr(root, "nas")] * 50, _asr(root, "disk"))
    assert {answer.status_code for answer, _ in refused} == {503}
    assert refused[0][0].json() == {"error": "The film's folder doesn't answer"}
    assert found.json() == {"error": "found"} and seconds < 2
    assert len(set(asking)) == 1


@pytest.mark.parametrize("link", ["film.mkv", "one.mkv", "a b.mkv"])
def test_a_link_into_a_folder_that_hangs_leaves_its_own_folder_free(folders, link):
    """One film of the disk lies on the NAS. The other films of the disk are found at once."""
    root, asking = folders
    (root / "disk" / "shelf").mkdir()
    (root / "disk" / "shelf" / link).symlink_to(root / "nas" / "film.mkv")
    name = link.replace(" ", "%2B")  # a plus sign for the space, as some clients send it
    transcribed = mock.patch("modules.api.routes.asr.routes_utils.get_clean_wav_or_error", return_value=(None, ("found", 418)))
    with transcribed:
        (refused, _), (found, seconds) = _answers(("POST", f"/asr?local_path={root}/disk/shelf/{name}", {}), _asr(root, "disk"))
    assert (refused.status_code, found.json()) == (503, {"error": "found"}) and seconds < 0.8
    assert len(asking) == 1


@pytest.mark.parametrize("field", ["local_path", "video_file"])
def test_the_upload_is_used_when_the_folder_hangs(folders, field):
    """The job works on the upload and doesn't go to the folder again."""
    root, asking = folders
    with mock.patch("modules.api.routes.asr.routes_utils.get_clean_wav_or_error", return_value=(None, ("found", 418))) as convert:
        ((answer, seconds),) = _answers(_asr(root, "nas", field, files={"audio_file": ("sound.wav", b"RIFF1234")}))
    assert answer.json() == {"error": "found"} and seconds < 3
    assert os.path.basename(convert.call_args.args[0]).startswith("upload_")
    assert len(asking) == 1


def test_the_request_keeps_its_notes(folders):
    """What the check notes for the request in its own thread (the path it logged) is there afterwards."""

    async def _check():
        utils.THREAD_CONTEXT.reset()
        utils.THREAD_CONTEXT.input_flags = ["-f", "s16le"]
        film = await local_path.ask_folder(source_resolution.resolve_local_path, f"{folders[0]}/disk/film.mkv", None)
        return film, utils.THREAD_CONTEXT.optimized_local_path_logged, utils.THREAD_CONTEXT.input_flags

    film, logged, flags = asyncio.run(_check())
    assert film == logged and flags == ["-f", "s16le"]
