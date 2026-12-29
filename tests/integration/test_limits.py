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
from modules.api.support.client_errors import ClientError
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
    """Refused before it's read, with the limit and the way out, for the client and in the log."""
    monkeypatch.setattr(config_limits, "MAX_UPLOAD_GB", 0.001)
    answer = _upload(client, 1_200_000, route)
    way_out = "Let the server read the file itself with local_path, or raise MAX_UPLOAD_GB."
    text = f"This upload is over the server's limit of 0.001 GB. {way_out}"
    assert (answer.status_code, answer.json()) == (413, {"error": text, "reason": "too_large"})
    assert [record.levelno for record in caplog.records if text in record.getMessage()] == [logging.WARNING]
    assert not _left(folder)


def test_the_message_names_whole_gigabytes(monkeypatch):
    """50 GB, not 50.0."""
    monkeypatch.setattr(limits.shutil, "disk_usage", lambda _: Usage(10**15, 0, 10**15))
    with pytest.raises(limits.TooMuch, match=r"^413: This upload is over the server's limit of 50 GB\. "):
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
    assert (answer.status_code, answer.json()["error"][:55]) == (413, "This upload is over the server's limit of 0.002 GB. Let")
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
@pytest.mark.parametrize(
    "fields",
    [
        {"initial_prompt": "a" * 1_000_001},
        {"a": "a" * 600_000, "b": "b" * 600_000},
        {"a": ["a" * 600_000] * 2},
        {"a": "あ" * 330_000, "b": "あ" * 10_000},
    ],
    ids=["one", "together", "one name", "in bytes"],
)
def test_the_text_of_a_form(client, folder, route, fields):
    """One long field, or several that are too long together. The upload beside them doesn't count."""
    answer = _upload(client, 1_500_000, route, **fields)
    assert (answer.status_code, answer.json()) == (413, {"error": limits.TOO_MUCH_TEXT, "reason": "too_large"})
    assert not _left(folder)


@pytest.mark.parametrize("route", ["/asr", "/detect-language"])
@pytest.mark.parametrize("fields, files, code", [(100, 9, 200), (101, 1, 400), (1, 11, 400)])
def test_the_parts_of_a_form(client, route, fields, files, code):
    """Too many are refused by the web framework, before the route would go on without them."""
    sent = [("audio_file", ("film.mkv", io.BytesIO(b"x"))) for _ in range(files)]
    with mock.patch(f"modules.api.routes.{'asr' if route == '/asr' else 'detect'}.routes_utils.parse_form_data", return_value={}) as parsed:
        answer = client.post(route, files=sent, data={f"field{number}": "x" for number in range(fields)})
    assert parsed.call_count == (1 if code == 200 else 0)
    assert ("Too many" in str(answer.json())) is (code == 400)


@pytest.mark.parametrize(
    "size, usage, fits",
    [
        (2_000_000_000, Usage(9 * 10**9, 0, 2_000_000_000), True),
        (2_000_000_001, Usage(9 * 10**9, 0, 2_000_000_000), False),
        (1024 * 1024, Usage(9 * 10**9, 0, 0), True),  # stays in memory
        (1024 * 1024 + 1, Usage(9 * 10**9, 0, 0), False),
        (2_000_000_000, Usage(0, 0, 0), True),  # a file system without numbers can't be told
    ],
)
def test_the_room_on_the_disk(monkeypatch, folder, size, usage, fits):
    """Only the copy that arrives counts. Whether there's a second one isn't known yet."""
    asked = []
    monkeypatch.setattr(limits.shutil, "disk_usage", lambda path: asked.append(path) or usage)
    check = getattr(limits, "_check_announced")
    if fits:
        check(size, True)
    else:
        with pytest.raises(limits.TooMuch) as refused:
            check(size, True)
        assert (refused.value.status_code, refused.value.reason) == (507, "no_disk_space")
    assert set(asked) <= {str(folder / "spool")}


@pytest.mark.parametrize(
    "size, free, text",
    [
        (2_000_000_001, 2_000_000_000, "this upload of 2.1 GB. The largest that fits now is 2 GB."),
        (61 * limits.GB, 1_960_000_000, "this upload of 61 GB. The largest that fits now is 1.9 GB."),
        (5_000_000, 0, "this upload of 5 MB. The largest that fits now is 0 MB."),
    ],
)
def test_no_room_never_names_the_same_size_twice(client, monkeypatch, size, free, text):
    """The upload's size is rounded up, the room down."""
    monkeypatch.setattr(config_limits, "MAX_UPLOAD_GB", 0)
    monkeypatch.setattr(limits.shutil, "disk_usage", lambda _: Usage(10**12, 0, free))
    answer = client.post("/asr", content=b"", headers={"Content-Type": "multipart/form-data; boundary=b", "Content-Length": str(size)})
    assert (answer.status_code, answer.json()["reason"]) == (507, "no_disk_space")
    assert answer.json()["error"].endswith(text)


def test_a_disk_that_does_not_answer_refuses_nothing(monkeypatch):
    """Then the upload is tried, as before."""
    monkeypatch.setattr(shutil, "disk_usage", mock.Mock(side_effect=OSError))
    getattr(limits, "_check_announced")(2 * limits.GB, True)


@pytest.fixture(name="sound")
def fixture_sound(folder):
    """A film that says one length and has another. Asks /asr, gives the answer, FFmpeg and the files whose length was asked."""
    (folder / "film.mkv").write_bytes(b"film")

    def convert(_source, wav, *_args, **_kwargs):
        with open(wav, "wb") as file:
            file.write(b"sound")

    def _sound(client, says, has, by_path=True):
        length = mock.Mock(side_effect=lambda path, *_: has if path == ffmpeg.call_args.args[1] else says)
        ffmpeg = mock.Mock(side_effect=convert, call_args=mock.Mock(args=("", "")))
        with (
            mock.patch("modules.core.utils.get_audio_duration", length),
            mock.patch("modules.core.utils._run_ffmpeg_standardization", ffmpeg),
        ):
            answer = client.post("/asr", params={"local_path": str(folder / "film.mkv")}) if by_path else _upload(client, 2_000)
        return answer, ffmpeg, [call.args[0] for call in length.call_args_list]

    return _sound


@pytest.mark.parametrize("by_path", [True, False], ids=["path", "upload"])
@pytest.mark.parametrize("says", [60.0, 100 * 3600.0], ids=["short", "long"])
def test_audio_that_is_too_long(client, folder, sound, says, by_path):
    """The conversion ends just behind the limit, and the film is refused whole, not cut short. Nothing is left of it."""
    answer, ffmpeg, asked = sound(client, says, 72 * 3600 + 1.0, by_path)
    text = "This audio is longer than the server's limit of 72 hours. Split the file, or raise MAX_AUDIO_HOURS."
    assert (answer.status_code, answer.json()) == (413, {"error": text, "reason": "too_large"})
    assert ffmpeg.call_args.kwargs["flags"] == [*utils.STANDARD_AUDIO_FLAGS, "-t", "259201"]
    assert asked.count(ffmpeg.call_args.args[1]) == 1
    assert not _left(folder)


def test_a_wrong_claim_refuses_nothing(client, sound):
    """An .aac of under two hours can say it's 89 hours long. It's transcribed."""
    heard = {"text": "Hello.", "segments": [{"start": 0.0, "end": 1.0, "text": "Hello."}], "language": "en"}
    with (
        mock.patch("modules.api.routes.asr._detect_lang_for_transcription", return_value="en"),
        mock.patch("modules.api.routes.asr._run_transcription", return_value=heard) as transcribed,
    ):
        answer, *_ = sound(client, 89 * 3600.0, 6600.0)
    assert (answer.status_code, transcribed.call_count) == (200, 1)


def test_a_detection_has_no_limit_on_the_length(client, folder):
    """It only listens to samples of the film."""
    (folder / "film.mkv").write_bytes(b"film")
    with (
        mock.patch("modules.core.utils.get_audio_duration", return_value=100 * 3600.0),
        mock.patch("modules.api.routes.detect.language_detection.run_voting_detection", return_value={"language_code": "en"}) as detect,
    ):
        answer = client.post("/detect-language", params={"local_path": str(folder / "film.mkv")})
    assert (answer.status_code, detect.call_count) == (200, 1)


def test_the_history_has_the_code_of_a_refused_detection(client, folder):
    """Not a 500 for everything."""
    (folder / "film.mkv").write_bytes(b"film")
    kept = []
    with (
        mock.patch("modules.core.utils.get_audio_duration", side_effect=ClientError("Too much.", 413)),
        mock.patch("modules.monitoring.history_manager.log_completed_task", kept.append),
    ):
        answer = client.post("/detect-language", params={"local_path": str(folder / "film.mkv")})
    assert (answer.status_code, [task["result"]["status_code"] for task in kept]) == (413, [413])


@pytest.mark.parametrize("most, text", [(1, "limit of 1 hour."), (0.01, "limit of 0.01 hours.")])
def test_a_small_limit_is_named_as_it_is(monkeypatch, most, text):
    """Not as 0 hours."""
    monkeypatch.setattr(config_limits, "MAX_AUDIO_HOURS", most)
    with pytest.raises(ValueError, match=text):
        limits.check_length(3601)


def test_no_limit_on_the_length(monkeypatch):
    """0 takes the limit off, in front of the conversion and in it."""
    monkeypatch.setattr(config_limits, "MAX_AUDIO_HOURS", 0)
    limits.check_length(1e9)
    assert not config_limits.ffmpeg_end()
