"""Jobs from programs and from web pages, through the whole app, with no key set."""

import io

import pytest

import holywhisper
from tests.conftest import FlaskCompatibleClient

#: Bazarr's Whisper provider and the HolyArrs plugin send raw audio, and nothing about a page.
_PROGRAMS = [{"User-Agent": "Subliminal/2.2"}, {"User-Agent": "Go-http-client/1.1", "Accept": "application/json"}]
_PATHS = [
    "/asr?task=transcribe&language=en&output=srt&encode=false&video_file=%2Ftv%2Fshow.mkv",
    "/detect-language?encode=false&video_file=%2Ftv%2Fshow.mkv",
]


@pytest.fixture(name="post")
def _post(request, monkeypatch):
    """Post raw audio to the app under a host name. The model is a stand-in (routes_app), the middleware is real."""
    request.getfixturevalue("routes_app")
    for name in ("API_KEY", "WHISPER_API_KEY", "ADMIN_API_KEY", "TRUSTED_HOSTS", "CORS_ORIGINS", "CORS_ALLOWED_ORIGINS", "CORS_ALLOW_ALL"):
        monkeypatch.delenv(name, raising=False)
    client = FlaskCompatibleClient(holywhisper.create_app(testing=True))

    def post(path: str, host: str, headers: dict):
        audio = {"audio_file": (io.BytesIO(b"\x00\x01" * 1000), "audio.raw")}
        return client.post(path, data=audio, content_type="multipart/form-data", headers={"Host": host, **headers})

    return post


@pytest.mark.parametrize("host", ["10.0.0.5:9000", "[fd00::5]:9000", "holywhisper:9000", "whisper.example.org:9000", "whisper.example.org"])
@pytest.mark.parametrize("program", _PROGRAMS)
@pytest.mark.parametrize("path", _PATHS)
def test_programs_need_no_setting(post, path, program, host):
    """By IP address, container name or a real domain name."""
    assert post(path, host, program).status_code == 200


@pytest.mark.parametrize("path", _PATHS)
def test_a_page_has_to_be_one_of_ours(post, path):
    """The dashboard's own address is, any other page is refused with the reason."""
    assert post(path, "nas:9000", {"Origin": "http://nas:9000"}).status_code == 200

    refused = post(path, "nas:9000", {"Origin": "https://app.example.com"})

    assert refused.status_code == 403
    assert b"add https://app.example.com to CORS_ORIGINS" in refused.data
