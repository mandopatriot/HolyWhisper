"""An upload is read as one media file, whatever its name says. Real FFmpeg, no model."""

import io
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="real ffmpeg not available")


@pytest.fixture(name="tone")
def _tone(tmp_path):
    """A second of sound in a .ts file."""
    path = tmp_path / "tone.ts"
    source = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1"]
    subprocess.run(["ffmpeg", "-loglevel", "error", *source, "-c:a", "mp2", str(path)], check=True)
    return path


def _post(client, content: bytes, name: str):
    return client.post("/asr?output=txt", data={"audio_file": (io.BytesIO(content), name)}, content_type="multipart/form-data")


@pytest.mark.parametrize("name", ["list.m3u8", "list.m3u", "LIST.M3U8"])
def test_a_playlist_is_not_a_media_file(routes_client, tone, name):
    """It names other files, and an upload has none beside it."""
    playlist = f"#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:10\n#EXTINF:1.0,\n{tone}\n#EXT-X-ENDLIST\n"

    response = _post(routes_client, playlist.encode(), name)

    assert response.status_code == 400
    assert b"invalid media format" in response.data


@pytest.mark.parametrize("name", ["tone.ts", "tone", "tone.m3u8"])
def test_a_media_file_is_read_by_its_content(routes_client, tone, name):
    """Its own extension, none, or a wrong one."""
    assert _post(routes_client, tone.read_bytes(), name).status_code == 200
