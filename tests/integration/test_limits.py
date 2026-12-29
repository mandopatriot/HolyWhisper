"""What a request may bring. The limits are set small here, so no test sends real gigabytes."""

import io
import logging
import shutil
import tempfile
from collections import namedtuple
from functools import partial
from unittest import mock

import pytest

from modules.api.support import limits
from modules.core import config, config_limits, utils

ROUTES = ["/asr", "/detect-language", "/v1/audio/transcriptions"]
Usage = namedtuple("Usage", "total used free")


@pytest.fixture(name="folder", autouse=True)
def fixture_folder(tmp_path, monkeypatch):
    """The temp folders under tmp_path, and an engine that is ready."""
    for name in ("temp", "disk", "spool"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(config, "TEMP_DIR", str(tmp_path / "temp"))
    monkeypatch.setattr(config, "PERSISTENT_TEMP_DIR", str(tmp_path / "disk"))
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path)])
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "spool"))
    monkeypatch.setattr("modules.api.routes.asr.model_manager.is_engine_initialized", lambda: True)
    monkeypatch.setattr("modules.api.routes.detect.model_manager.is_engine_initialized", lambda: True)
    return tmp_path


def _upload(client, size, route="/asr", **fields):
    return client.post(route, files={"audio_file": ("film.mkv", io.BytesIO(b"x" * size))}, data=fields)


def _in_pieces(client, body, content_type, route="/asr"):
    """Sent without a Content-Length."""
    pieces = iter(partial(io.BytesIO(body).read, 50_000), b"")
    return client.post(route, content=pieces, headers={"Content-Type": content_type})


def _left(folder):
    return [path for name in ("temp", "disk", "spool") for path in (folder / name).iterdir()]


@pytest.mark.parametrize("route", ROUTES)
def test_an_upload_over_the_limit(client, monkeypatch, caplog, folder, route):
    """Refused before it's read, with what was sent, the limit and the way out, for the client and in the log."""
    monkeypatch.setattr(config_limits, "MAX_UPLOAD_GB", 0.001)
    answer = _upload(client, 1_200_000, route)
    way_out = "Let the server read the file itself with local_path, or raise MAX_UPLOAD_GB."
    text = f"This upload is 1.2 MB and the server takes up to 1 MB. {way_out}"
    assert (answer.status_code, answer.json()) == (413, {"error": text, "reason": "too_large"})
    assert [record.levelno for record in caplog.records if text in record.getMessage()] == [logging.WARNING]
    assert not _left(folder)


def test_the_message_names_whole_gigabytes(monkeypatch):
    """61 GB, not 61.0."""
    monkeypatch.setattr(limits.shutil, "disk_usage", lambda _: Usage(0, 0, 10**15))
    with pytest.raises(limits.TooMuch, match=r"^413: This upload is 61 GB and the server takes up to 50 GB\. "):
        getattr(limits, "_check_announced")(61 * limits.GB, True)


@pytest.mark.parametrize("most", [0.0012, 0], ids=["under", "off"])
def test_an_upload_that_fits_goes_on(client, monkeypatch, most):
    """Just under the limit, or with the limit off, the request gets to the conversion."""
    monkeypatch.setattr(config_limits, "MAX_UPLOAD_GB", most)
    with mock.patch("modules.api.support.audio_standardization.utils.convert_to_wav", return_value=None) as convert:
        answer = _upload(client, 1_190_000)
    assert (answer.status_code, convert.call_count) == (400, 1)


@pytest.mark.parametrize("route", [*ROUTES, "/v1/audio/translations", "/detectlang"])
def test_an_upload_without_its_size_is_counted(client, monkeypatch, folder, route):
    """It's refused once it has sent too much, and what arrived is gone."""
    monkeypatch.setattr(config_limits, "MAX_UPLOAD_GB", 0.002)
    head = b'--b\r\nContent-Disposition: form-data; name="audio_file"; filename="film.mkv"\r\n\r\n'
    answer = _in_pieces(client, head + b"x" * 3_000_000 + b"\r\n--b--\r\n", "multipart/form-data; boundary=b", route)
    assert (answer.status_code, answer.json()["error"][:51]) == (413, "This upload is over the server's limit of 2 MB. Let")
    assert not _left(folder)


@pytest.mark.parametrize("in_pieces", [False, True])
@pytest.mark.parametrize("size, code", [(999_000, 400), (1_000_100, 413)])
def test_a_json_body(client, in_pieces, size, code):
    """The 400 is the route's own, because no sound was sent."""
    body = b'{"initial_prompt": "' + b"a" * size + b'"}'
    kind = "application/json"
    answer = _in_pieces(client, body, kind) if in_pieces else client.post("/asr", content=body, headers={"Content-Type": kind})
    assert answer.status_code == code
    assert (limits.TOO_MUCH_TEXT == answer.json()["error"]) is (code == 413)


@pytest.mark.parametrize("route", ["/asr", "/detect-language"])
@pytest.mark.parametrize("fields", [{"initial_prompt": "a" * 1_000_001}, {"a": "a" * 600_000, "b": "b" * 600_000}], ids=["one", "together"])
def test_the_text_of_a_form(client, folder, route, fields):
    """One long field, or several that are too long together. The upload beside them doesn't count."""
    answer = _upload(client, 1_500_000, route, **fields)
    assert (answer.status_code, answer.json()) == (413, {"error": limits.TOO_MUCH_TEXT, "reason": "too_large"})
    assert not _left(folder)


@pytest.mark.parametrize(
    "free, one_disk, fits",
    [
        ({"spool": 3, "temp": 1, "disk": 3}, True, False),
        ({"spool": 5, "temp": 1, "disk": 5}, True, True),
        ({"spool": 3, "temp": 1, "disk": 3}, False, True),
        ({"spool": 1, "temp": 9, "disk": 9}, False, False),
        ({"spool": 9, "temp": 1, "disk": 1}, False, False),
    ],
)
def test_the_room_on_the_disk(monkeypatch, caplog, free, one_disk, fits):
    """An upload of 2 GB is written twice: as it arrives, and into the first of our folders with room for it."""
    monkeypatch.setattr(limits.shutil, "disk_usage", lambda folder: Usage(0, 0, free[folder.rsplit("/", 1)[1]] * limits.GB))
    monkeypatch.setattr(limits.os, "stat", lambda folder: mock.Mock(st_dev=0 if one_disk else folder))
    check = getattr(limits, "_check_announced")
    if fits:
        check(2 * limits.GB, True)
        return
    with pytest.raises(limits.TooMuch) as refused:
        check(2 * limits.GB, True)
    assert (refused.value.status_code, refused.value.reason) == (507, "no_disk_space")
    assert "The server's disk has no room for this upload of 2 GB. The largest that fits now is 1" in caplog.text


def test_a_disk_that_does_not_answer_refuses_nothing(monkeypatch):
    """Then the upload is tried, as before."""
    monkeypatch.setattr(shutil, "disk_usage", mock.Mock(side_effect=OSError))
    getattr(limits, "_check_announced")(2 * limits.GB, True)


@pytest.mark.parametrize("route", ["/asr", "/detect-language"])
@pytest.mark.parametrize("by_path", [True, False], ids=["path", "upload"])
def test_audio_that_is_too_long(client, folder, route, by_path):
    """Also for a file the server reads itself. Nothing is converted."""
    (folder / "film.mkv").write_bytes(b"film")
    with (
        mock.patch("modules.core.utils.get_audio_duration", return_value=100 * 3600.0),
        mock.patch("modules.core.utils._run_ffmpeg_standardization") as ffmpeg,
    ):
        answer = client.post(route, params={"local_path": str(folder / "film.mkv")}) if by_path else _upload(client, 2_000, route)
    text = "This audio is 100 hours long and the server takes up to 72 hours. Split the file, or raise MAX_AUDIO_HOURS."
    assert (answer.status_code, answer.json()["error"], ffmpeg.call_count) == (413, text, 0)
    assert not _left(folder)


def test_a_file_that_says_it_is_shorter(client, folder):
    """The conversion ends just behind the limit, and the film is refused whole, not cut short."""
    (folder / "film.mkv").write_bytes(b"film")
    asked = []

    def length(path, *_):
        asked.append(path)
        return 60.0 if path.endswith("film.mkv") else 72 * 3600 + 1.0

    def convert(_source, wav, *_args, **_kwargs):
        with open(wav, "wb") as file:
            file.write(b"sound")

    with (
        mock.patch("modules.core.utils.get_audio_duration", side_effect=length),
        mock.patch("modules.core.utils._run_ffmpeg_standardization", side_effect=convert) as ffmpeg,
    ):
        answer = client.post("/asr", params={"local_path": str(folder / "film.mkv")})
    assert (answer.status_code, answer.json()["reason"]) == (413, "too_large")
    assert ffmpeg.call_args.kwargs["flags"] == [*utils.STANDARD_AUDIO_FLAGS, "-t", "259201"]
    assert asked.count(ffmpeg.call_args.args[1]) == 1
    assert not _left(folder)


def test_no_limit_on_the_length(monkeypatch):
    """0 takes the limit off, in front of the conversion and in it."""
    monkeypatch.setattr(config_limits, "MAX_AUDIO_HOURS", 0)
    limits.check_length(1e9)
    assert not config_limits.ffmpeg_end()
