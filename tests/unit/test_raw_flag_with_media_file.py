"""A media file sent with encode=false is read as the file it is, and raw sound stays raw sound."""

import io
import shutil
import subprocess
from unittest import mock

import pytest
from fastapi import UploadFile

from modules.api.support import request_utils
from modules.core import utils

RAW_FLAGS = ["-f", "s16le", "-ar", "16000", "-ac", "1"]


async def _flags_after_upload(monkeypatch, tmp_path, content: bytes, params: dict):
    """The input flags a worker gets for an upload with this content and these query parameters."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "input_flags", None)
    stored = tmp_path / "upload_1.bin"
    stored.write_bytes(content)
    request = mock.MagicMock()
    request.query_params = params
    upload = UploadFile(file=io.BytesIO(content), filename="film.bin")
    with mock.patch("modules.api.support.request_utils.materialize_upload_file", return_value=(str(stored), "film.bin")):
        _, path = await request_utils.resolve_and_materialize_upload(None, upload, None, {}, request)
    assert path == str(stored)
    return utils.THREAD_CONTEXT.input_flags


@pytest.mark.anyio
@pytest.mark.parametrize("params", [{"encode": "false"}, {"encode": "0"}, {"raw_pcm": "true"}])
@pytest.mark.parametrize(
    "start",
    [
        b"RIFF\x24\x08\x00\x00WAVEfmt ",
        b"RIFF\x24\x08\x00\x00AVI LIST",
        b"\x1a\x45\xdf\xa3\x01\x00\x00\x00\x00\x00\x00\x23",
        b"OggS\x00\x02\x00\x00\x00\x00\x00\x00",
        b"fLaC\x00\x00\x00\x22\x10\x00\x10\x00",
        b"ID3\x04\x00\x00\x00\x00\x00\x23TSSE",
        b"\x00\x00\x00\x0aftypisom",
    ],
)
async def test_a_media_file_is_not_read_as_raw_sound(monkeypatch, tmp_path, start, params):
    """Each known beginning wins over the request, also where a size field holds a line break."""
    assert await _flags_after_upload(monkeypatch, tmp_path, start + b"\x00" * 64, params) is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "start",
    [
        b"",
        b"\x00" * 12,
        b"\xff\xfb\x90\x64" + b"\x00" * 8,
        b"RIFF\x24\x08\x00\x00CDXA",
        b"ID3\x00\x00\x00\x00\x00",
        b"\x01\x00OggS",
    ],
)
async def test_raw_sound_stays_raw_sound(monkeypatch, tmp_path, start):
    """Silence, an empty upload, and samples that only look a little like a file keep the flags of the request."""
    assert await _flags_after_upload(monkeypatch, tmp_path, start, {"encode": "false"}) == RAW_FLAGS


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.anyio
async def test_a_wav_file_with_encode_false_keeps_its_length(monkeypatch, tmp_path):
    """Two seconds at 44.1 kHz in stereo are two seconds for the engine, not eleven seconds of noise."""
    source = tmp_path / "tone.wav"
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=44100", "-ac", "2"]
    subprocess.run(["ffmpeg", "-v", "error", *tone, str(source)], check=True)
    flags = await _flags_after_upload(monkeypatch, tmp_path, source.read_bytes(), {"encode": "false"})
    clean_wav = utils.convert_to_wav(str(source), input_flags=flags)
    assert utils.get_audio_duration(clean_wav) == pytest.approx(2.0, abs=0.1)
