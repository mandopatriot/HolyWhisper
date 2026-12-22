"""A film whose folder fails halfway: ffmpeg takes the read error for the end of the film and exits with 0.

The lines are ffmpeg 9.0.3's own, for a film whose reads fail from the middle on and for damaged and cut-off films.
"""

from unittest import mock

import pytest

from modules.api.support import request_utils as routes_utils
from modules.core import utils
from modules.inference.pipeline import full_band_isolation

_FOLDER_FAILED = [
    ["[in#0/matroska,webm @ 0x5566a09b8f80] Read error", "[in#0/matroska,webm @ 0x5566a09b8c80] Error during demuxing: Input/output error"],
    ["[in#0/matroska,webm @ 0x6019b47bac80] Error during demuxing: Stale file handle"],
    [
        "[in#0/mov,mp4,m4a,3gp,3g2,mj2 @ 0x62385c26cf80] stream 1, offset 0x3e2b4b: partial file",
        "[in#0/mov,mp4,m4a,3gp,3g2,mj2 @ 0x62385c26cc80] Error during demuxing: Connection timed out",
    ],
    ["[in#0/mpegts @ 0x64191e5a9c80] Error during demuxing: Transport endpoint is not connected"],
    ["[in#0/mpegts @ 0x5f52fb1efc80] Error during demuxing: Host is down"],
]
_FILM_DAMAGED = [
    ["[in#0/matroska,webm @ 0x5d87d3f0cf80] File ended prematurely"],
    ["[in#0/mov,mp4,m4a,3gp,3g2,mj2 @ 0x64f190e78f80] stream 1, offset 0x3fbb21: partial file"],
    ["[in#0/matroska,webm @ 0x5dbb29ecbf80] 0x00 at pos 8280280 (0x7e58d8) invalid as first byte of an EBML number"],
    ["[aist#0:1/aac @ 0x63a776da0ec0] Error submitting packet to decoder: Invalid data found when processing input"],
    ["[in#0/aac @ 0x611c1fc06c80] Error during demuxing: Invalid data found when processing input"],
]


@pytest.fixture(name="film")
def _film(tmp_path):
    """A film, with the temp folder at tmp_path/temp."""
    (tmp_path / "temp").mkdir()
    path = tmp_path / "film.mkv"
    path.write_bytes(b"film")
    with (
        mock.patch("modules.core.utils.config.get_temp_dir", return_value=str(tmp_path / "temp")),
        mock.patch("modules.core.utils.get_audio_duration", return_value=180.0),
        mock.patch("modules.api.support.audio_standardization.model_manager"),
    ):
        yield path


def _ffmpeg(lines):
    """An ffmpeg that writes its progress and ``lines`` and exits with 0."""

    def run(_command, timeout, on_line):
        assert timeout
        for line in ["out_time_ms=88922688\n", *(f"{line}\n" for line in lines), "speed= 600x\n", "progress=end\n"]:
            on_line(line)
        return 0

    return mock.patch("modules.core.process_exec.run_stream", side_effect=run)


@pytest.mark.parametrize("lines", _FOLDER_FAILED)
def test_a_folder_that_fails_halfway_fails_the_job(film, lines):
    """The client hears why, ffmpeg runs once, and the shortened sound is gone."""
    with _ffmpeg(lines) as ffmpeg:
        wav, error = routes_utils.get_clean_wav_or_error(str(film))
    assert wav is None
    assert error == ("The film couldn't be read to its end: its folder gave a read error", 503)
    assert ffmpeg.call_count == 1
    assert not list((film.parent / "temp").iterdir())


@pytest.mark.parametrize("lines", _FILM_DAMAGED)
def test_a_damaged_or_cut_off_film_goes_through(film, lines):
    """What can be read of such a film is transcribed, as before."""
    with _ffmpeg(lines):
        wav, error = routes_utils.get_clean_wav_or_error(str(film))
    assert wav and error is None


def test_a_folder_that_fails_during_the_full_band_reading_leaves_the_whole_sound(film):
    """Isolation then takes the request's own 16 kHz sound, which is complete, and not the shortened one."""
    with mock.patch.object(full_band_isolation.config_uvr, "UVR_FULL_BAND", True), _ffmpeg(_FOLDER_FAILED[0]):
        full_band_isolation.remember_source(str(film), None)
        try:
            assert full_band_isolation.isolation_input("whole.wav") == "whole.wav"
        finally:
            full_band_isolation.forget_source()
    assert not list((film.parent / "temp").iterdir())


def test_the_reason_is_in_the_log(film, caplog):
    """ffmpeg's words for the error are for the operator."""
    with _ffmpeg(_FOLDER_FAILED[1]), pytest.raises(RuntimeError, match=r"couldn't be read to its end \(Stale file handle\)"):
        utils.convert_to_wav(str(film))
    assert "Stale file handle" in caplog.text


@pytest.mark.parametrize("returncode", [0, 183])
def test_language_detection_says_so_too(client, film, returncode):
    """A folder that fails while the samples are cut: 503, not a language from the samples that were left or from a second reading.

    ffmpeg exits with 0 or 183, depending on how far it got.
    """
    answer = mock.Mock(returncode=returncode, stdout="", stderr="\n".join(_FOLDER_FAILED[2]))
    with (
        mock.patch("modules.api.support.source_resolution.get_approved_roots", return_value=[str(film.parent)]),
        mock.patch("modules.api.routes.detect.model_manager.is_engine_initialized", return_value=True),
        mock.patch("modules.core.process_exec.run_capture", return_value=answer),
        mock.patch("modules.inference.runtime.model_manager.run_language_detection") as second_reading,
    ):
        response = client.post(f"/detect-language?local_path={film}")
    assert response.status_code == 503
    assert b"couldn't be read to its end" in response.data
    second_reading.assert_not_called()
