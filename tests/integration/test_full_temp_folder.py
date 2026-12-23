"""With the temp folder and the disk full, a request gets 503 ``no_temp_space``: the file is fine, so nobody should give it up."""

import errno
import io
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from modules.api.support import request_utils
from modules.core import config, utils

FULL = {"error": "The server's temp folder is full.", "reason": "no_temp_space"}


@pytest.fixture(name="film")
def fixture_film(tmp_path, monkeypatch):
    """A film in an approved folder, with the temp folder at tmp_path/temp and an engine that is ready."""
    (tmp_path / "temp").mkdir()
    monkeypatch.setattr(config, "TEMP_DIR", str(tmp_path / "temp"))
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path)])
    monkeypatch.setattr("modules.api.routes.asr.model_manager.is_engine_initialized", lambda: True)
    monkeypatch.setattr("modules.api.routes.detect.model_manager.is_engine_initialized", lambda: True)
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    return film


def _upload(client, route="/asr", size=2_000_000):
    return client.post(route, files={"audio_file": ("film.mkv", io.BytesIO(b"x" * size))})


@pytest.mark.parametrize("by_path", [True, False], ids=["path", "upload"])
def test_no_room_for_the_converted_sound(client, film, by_path):
    """ffmpeg runs out of space in the temp folder and once more on the disk."""
    full = RuntimeError("FFmpeg failed with return code 228 (No space left)")
    with (
        mock.patch("modules.core.utils._run_ffmpeg_standardization", side_effect=full) as ffmpeg,
        mock.patch("modules.core.utils.get_audio_duration", return_value=5.0),
    ):
        answer = client.post("/asr", params={"local_path": str(film)}) if by_path else _upload(client)
    assert (answer.status_code, answer.json(), ffmpeg.call_count) == (503, FULL, 2)
    assert not list((film.parent / "temp").iterdir())


@pytest.mark.parametrize("window", [{}, {"start_ms": 0, "end_ms": 1000}], ids=["film", "window"])
def test_no_room_for_an_empty_file(client, film, monkeypatch, window):
    """A folder without inodes, or over its quota, takes not even that."""
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", mock.Mock(side_effect=OSError(errno.ENOSPC, "full")))
    facts = '{"streams": [{"index": 0, "codec_type": "audio"}], "format": {"duration": "5"}}'
    with mock.patch("modules.core.process_exec.run_capture", return_value=mock.Mock(returncode=0, stdout=facts, stderr="")):
        answer = client.post("/asr", params={"local_path": str(film)} | window)
    assert (answer.status_code, answer.json()) == (503, FULL)


def test_no_room_for_the_upload_in_the_temp_folder(client, film, monkeypatch):
    """The device behind the file is always full. Nothing of the upload stays."""
    path = film.parent / "temp" / "upload.mkv"
    path.symlink_to("/dev/full")
    monkeypatch.setattr(request_utils, "_build_upload_tmp_path", lambda *_, **__: str(path))
    answer = _upload(client)
    assert (answer.status_code, answer.json()) == (503, FULL)
    assert not path.is_symlink()
    assert Path("/dev/full").exists()


@pytest.mark.parametrize("route", ["/asr", "/detect-language", "/v1/audio/transcriptions"])
@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
def test_no_room_while_the_upload_arrives(client, film, monkeypatch, route, code):
    """An upload over 1 MB is written to the disk before the route sees it."""
    monkeypatch.setattr(tempfile, "TemporaryFile", mock.Mock(side_effect=OSError(code, "full")))
    answer = _upload(client, route)
    assert (answer.status_code, answer.json()) == (503, FULL)


def test_another_error_while_the_upload_arrives_stays_a_400(client, film, monkeypatch):
    """As before."""
    monkeypatch.setattr(tempfile, "TemporaryFile", mock.Mock(side_effect=OSError(errno.EIO, "broken")))
    answer = _upload(client)
    assert (answer.status_code, answer.json()) == (400, {"detail": "There was an error parsing the body"})


def test_the_history_says_503(client, film):
    """The dashboard shows the same status as the answer."""
    with (
        mock.patch("modules.api.routes.asr.model_manager.record_task_failure") as failure,
        mock.patch("modules.core.utils._run_ffmpeg_standardization", side_effect=OSError(errno.ENOSPC, "No space left on device")),
        mock.patch("modules.core.utils.get_audio_duration", return_value=5.0),
    ):
        assert client.post("/asr", params={"local_path": str(film)}).status_code == 503
    failure.assert_called_once_with(FULL["error"], 503, context="ASR")
    assert not utils.get_tracked_files()
