"""Vocal isolation reads the request's full-band media when it has some.

HQ_3 separates far better from 44.1 kHz stereo than from the 16 kHz mono WAV the decoder
gets (S01E05, 10 minutes: WER 0.100 against 0.164), so isolation now reads the original
media, with the same stream and delay correction, and raw-PCM uploads keep the old path.
"""

import wave
from unittest import mock

import pytest

from modules.core import config_uvr, utils
from modules.inference.pipeline import full_band_isolation
from modules.inference.runtime import model_manager

PCM_FLAGS = ["-f", "s16le", "-ar", "16000", "-ac", "1"]


@pytest.fixture(autouse=True)
def _clean_context(monkeypatch):
    monkeypatch.setattr(config_uvr, "UVR_FULL_BAND", True)
    full_band_isolation.forget_source()
    yield
    full_band_isolation.forget_source()


def _wav(path, channels, rate):
    wav = wave.Wave_write(str(path))
    wav.setnchannels(channels)
    wav.setsampwidth(2)
    wav.setframerate(rate)
    wav.writeframes(b"\x00\x00" * channels * 10)
    wav.close()
    return str(path)


def test_container_source_is_remembered_with_its_stream_and_delay():
    """A real media file is kept for isolation, with the stream and delay convert_to_wav used."""
    full_band_isolation.remember_source("/media/film.mkv", [], 1, "adelay=20|20")
    assert full_band_isolation.remembered_source() == {"path": "/media/film.mkv", "stream_index": 1, "delay_filter": "adelay=20|20"}


def test_raw_pcm_uploads_keep_the_16k_path():
    """Bazarr's encode=false PCM has nothing more to read."""
    full_band_isolation.remember_source("/tmp/upload.raw", PCM_FLAGS)
    assert full_band_isolation.remembered_source() is None


def test_the_setting_turns_it_off(monkeypatch):
    """UVR_FULL_BAND=false keeps every request on the 16 kHz path."""
    monkeypatch.setattr(config_uvr, "UVR_FULL_BAND", False)
    full_band_isolation.remember_source("/media/film.mkv", [])
    assert full_band_isolation.remembered_source() is None


def test_a_new_request_forgets_the_last_source():
    """A raw-PCM request after a container request must not reuse its file."""
    full_band_isolation.remember_source("/media/film.mkv", [])
    full_band_isolation.remember_source("/tmp/upload.raw", PCM_FLAGS)
    assert full_band_isolation.remembered_source() is None


def test_isolation_reads_the_full_band_preparation(tmp_path):
    """With a source, isolation gets the 44.1 kHz preparation made with its stream and delay."""
    source = _wav(tmp_path / "film.wav", 2, 48000)
    full_band_isolation.remember_source(source, [], 2, None)
    with mock.patch.object(utils, "prepare_full_band_for_uvr", return_value="/tmp/hq.wav") as prep:
        assert full_band_isolation.isolation_input("/tmp/clean16k.wav") == "/tmp/hq.wav"
    prep.assert_called_once_with(source, stream_index=2, delay_filter=None)


def test_isolation_falls_back_when_preparation_fails(tmp_path):
    """A failed full-band preparation isolates the 16 kHz WAV, as before."""
    full_band_isolation.remember_source(_wav(tmp_path / "film.wav", 2, 48000), [])
    with mock.patch.object(utils, "prepare_full_band_for_uvr", return_value=None):
        assert full_band_isolation.isolation_input("/tmp/clean16k.wav") == "/tmp/clean16k.wav"


def test_no_source_means_the_16k_wav():
    """Without a remembered source nothing changes."""
    assert full_band_isolation.isolation_input("/tmp/clean16k.wav") == "/tmp/clean16k.wav"


def test_finish_removes_the_preparation_and_keeps_the_stem(tmp_path):
    """The stem is decoded and the 44.1 kHz preparation removed."""
    prepared = _wav(tmp_path / "hq.wav", 2, 44100)
    assert full_band_isolation.finish(prepared, "/tmp/clean16k.wav", "/tmp/vocals.wav") == "/tmp/vocals.wav"
    assert not (tmp_path / "hq.wav").exists()


def test_finish_decodes_the_16k_wav_when_isolation_handed_its_input_back(tmp_path):
    """A failed isolation returns its input; the decoder then gets the request's own WAV."""
    prepared = _wav(tmp_path / "hq.wav", 2, 44100)
    assert full_band_isolation.finish(prepared, "/tmp/clean16k.wav", prepared) == "/tmp/clean16k.wav"


def test_prepare_for_uvr_leaves_a_ready_input_alone(tmp_path):
    """The full-band preparation is not normalized a third time."""
    ready = _wav(tmp_path / f"hq{utils.FULL_BAND_UVR_SUFFIX}", 2, 44100)
    with mock.patch.object(utils, "_convert_base") as convert:
        assert utils.prepare_for_uvr(ready) == ready
    convert.assert_not_called()


def test_prepare_for_uvr_still_converts_the_16k_wav(tmp_path):
    """The 16 kHz mono WAV is converted as before."""
    clean = _wav(tmp_path / "clean.wav", 1, 16000)
    with mock.patch.object(utils, "_convert_base", return_value=None) as convert:
        utils.prepare_for_uvr(clean)
    convert.assert_called_once()


def test_full_band_preparation_normalizes_twice_after_the_delay(tmp_path):
    """The FFmpeg command keeps the stream and delay, downmixes, then applies the filter twice at 44.1 kHz stereo."""
    source = _wav(tmp_path / "film.wav", 2, 48000)
    with mock.patch.object(utils, "run_ffmpeg_standardization") as run:
        utils.prepare_full_band_for_uvr(source, stream_index=1, delay_filter="adelay=20|20")
    args, kwargs = run.call_args
    env = args[3]
    norm = utils.STANDARD_NORMALIZATION_FILTERS
    # Downmix first, then the two passes, so the level matches the 16 kHz path.
    assert env["standard_normalization_filters"] == f"aformat=channel_layouts=stereo,aresample=44100,{norm},{norm}"
    assert kwargs["flags"] == utils.HQ_AUDIO_FLAGS
    assert kwargs["stream_index"] == 1
    assert kwargs["delay_filter"] == "adelay=20|20"
    assert kwargs["input_flags"] == []


def test_transcription_isolates_the_full_band_input_and_decodes_the_stem(tmp_path):
    """run_transcription's isolation step reads the preparation, decodes the stem, removes the preparation."""
    prepared = _wav(tmp_path / "hq.wav", 2, 44100)
    with (
        mock.patch.object(model_manager, "will_isolate_vocals", return_value=True),
        mock.patch.object(model_manager, "check_preemption"),
        mock.patch.object(full_band_isolation, "isolation_input", return_value=prepared),
        mock.patch.object(model_manager, "run_vocal_isolation_direct", return_value="/tmp/vocals.wav") as iso,
    ):
        assert model_manager._isolate_vocals_if_needed("/tmp/clean16k.wav", "GPU.0", {}) == "/tmp/vocals.wav"
    iso.assert_called_once_with(prepared, "GPU.0", force=True)
    assert not (tmp_path / "hq.wav").exists()


def test_prepare_for_uvr_converts_an_unmarked_441k_stereo_wav(tmp_path):
    """Only a file the full-band step wrote skips conversion, not any 44.1 kHz stereo WAV."""
    other = _wav(tmp_path / "native.wav", 2, 44100)
    with mock.patch.object(utils, "_convert_base", return_value=None) as convert:
        utils.prepare_for_uvr(other)
    convert.assert_called_once()


def test_isolation_falls_back_when_preparation_raises(tmp_path):
    """An error while preparing isolates the 16 kHz WAV instead of failing the request."""
    full_band_isolation.remember_source(_wav(tmp_path / "film.wav", 2, 48000), [])
    with mock.patch.object(utils, "prepare_full_band_for_uvr", side_effect=OSError("disk full")):
        assert full_band_isolation.isolation_input("/tmp/clean16k.wav") == "/tmp/clean16k.wav"


def test_full_band_preparation_is_marked_for_prepare_for_uvr(tmp_path):
    """The preparation carries the marker name, so the UVR worker uses it as it is."""
    converted = _wav(tmp_path / "tmpabc.wav", 2, 44100)
    with mock.patch.object(utils, "_convert_base", return_value=converted):
        marked = utils.prepare_full_band_for_uvr(str(tmp_path / "film.mkv"))
    assert marked.endswith(utils.FULL_BAND_UVR_SUFFIX)
    assert utils.is_uvr_ready_wav(marked)
    assert not (tmp_path / "tmpabc.wav").exists()
