"""FASTER-WHISPER's sound prepared in pieces (modules/inference/engines/fw_features.py): the same as in one go, with little memory."""

import sys
import tracemalloc
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.inference.engines import faster_whisper_engine, fw_features

RATE, HOP, SIZE, MELS = 16000, 160, 400, 80


class _Extractor:
    """What the library's extractor does, over the whole sound at once."""

    def __init__(self):
        self.sampling_rate, self.hop_length, self.n_fft = RATE, HOP, SIZE
        self.n_samples, self.nb_max_frames = 30 * RATE, 3000
        self.mel_filters = np.random.default_rng(1).random((MELS, SIZE // 2 + 1), np.float32) / 100

    def __call__(self, waveform, padding=160, chunk_length=None):
        if chunk_length is not None:
            self.n_samples, self.nb_max_frames = chunk_length * RATE, chunk_length * RATE // HOP
        sound = np.pad(np.pad(waveform.astype(np.float32), (0, padding)), SIZE // 2, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(sound, SIZE)[::HOP][:-1]
        spectrum = np.fft.rfft(frames * np.hanning(SIZE + 1)[:-1].astype(np.float32), axis=-1).astype(np.complex64)
        mel = np.log10(np.clip(self.mel_filters @ np.abs(spectrum.T) ** 2, 1e-10, None))
        return (np.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0


@pytest.fixture(name="extractors")
def _extractors(monkeypatch):
    """One that works as the library does, and one in pieces."""
    ours = type("FeatureExtractor", (_Extractor,), {"__call__": _Extractor.__call__})
    library = ModuleType("a_library")
    setattr(library, "FeatureExtractor", ours)
    monkeypatch.setitem(sys.modules, "a_library", library)
    model = type("WhisperModel", (), {"__module__": "a_library"})
    fw_features.in_pieces(model)
    once = ours.__call__
    fw_features.in_pieces(model)
    assert ours.__call__ is once
    return _Extractor(), ours()


def _sound(samples):
    """It gets louder, so the loudest place is in the last piece."""
    return (np.random.default_rng(2).normal(0, 0.1, samples) * np.linspace(0, 1, samples) ** 3).astype(np.float32)


_PIECE = fw_features.PIECE_FRAMES * HOP
#: Shorter than a window, around the length of a piece, and several pieces.
_LENGTHS = [1, 239, 240, 241, 399, 1600, 20 * RATE, _PIECE - 161, _PIECE - 160, _PIECE, _PIECE + 1, 3 * _PIECE + 777]


@pytest.mark.parametrize("samples", _LENGTHS)
def test_the_same_as_in_one_go(extractors, samples):
    """In shape, kind and value, whatever is left for the last piece."""
    whole, pieces = (extractor(_sound(samples)) for extractor in extractors)
    assert (pieces.shape, pieces.dtype) == (whole.shape, np.float32)
    np.testing.assert_allclose(pieces, whole, rtol=0, atol=1e-6)


_SILENCE, _WHOLE_NUMBERS = np.zeros(2 * _PIECE, np.float32), (_sound(2 * _PIECE) * 32767).astype(np.int16)


@pytest.mark.parametrize("sound", [_SILENCE, _WHOLE_NUMBERS, _sound(RATE).astype(np.float64)])
def test_silence_and_other_kinds_of_numbers(extractors, sound):
    """The result has the library's kind of number whatever comes in."""
    whole, pieces = (extractor(sound) for extractor in extractors)
    assert pieces.dtype == np.float32
    np.testing.assert_allclose(pieces, whole, rtol=0, atol=1e-6)


@pytest.mark.parametrize("samples", [240, 30 * RATE])
@pytest.mark.parametrize("asked", [{"padding": 0}, {"chunk_length": 20}])
def test_what_a_caller_can_ask_for(extractors, samples, asked):
    """No padding, or a shorter window. The library reads its length from the extractor after the call, and cuts no sound for it."""
    whole, pieces = (extractor(_sound(samples), **asked) for extractor in extractors)
    assert pieces.shape == whole.shape
    np.testing.assert_allclose(pieces, whole, rtol=0, atol=1e-6)
    seconds = asked.get("chunk_length", 30)
    assert (extractors[1].n_samples, extractors[1].nb_max_frames) == (seconds * RATE, seconds * 100)


def test_the_sound_is_not_held_several_times(extractors):
    """Ten minutes are 38 MB of sound. In one go they took about 600 MB beside it."""
    sound = _sound(600 * RATE)
    tracemalloc.start()
    try:
        extractors[1](sound)
        highest = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert highest < 80e6


def test_a_library_without_this_extractor_stays_as_it_is(caplog):
    """An update can move it. The film is then prepared as before, and the log says so."""
    assert not hasattr(sys.modules[__name__], "FeatureExtractor")
    fw_features.in_pieces(type("WhisperModel", (), {"__module__": __name__}))
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "a long one needs a lot of memory" in caplog.text
    fw_features.in_pieces(type("WhisperModel", (), {"__module__": "not_loaded_at_all"}))
    assert len(caplog.records) == 2


def test_the_log_is_quiet_when_it_works(extractors, caplog):
    """Loading a model again changes nothing and says nothing."""
    fw_features.in_pieces(type("WhisperModel", (), {"__module__": "a_library"}))
    assert not caplog.records and hasattr(type(extractors[1]).__call__, "__wrapped__")


def test_loading_a_model_puts_it_in(monkeypatch):
    """Without it everything else still works, and only a long film would show that it's missing."""
    library = ModuleType("a_library")
    kind = type("FeatureExtractor", (_Extractor,), {"__call__": _Extractor.__call__})
    setattr(library, "FeatureExtractor", kind)
    monkeypatch.setitem(sys.modules, "a_library", library)
    made = type("WhisperModel", (mock.MagicMock,), {"__module__": "a_library", "add_word_timestamps": _Extractor.__call__})
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=made))
    monkeypatch.setattr(faster_whisper_engine, "_ensure_ct2_weights", str)
    faster_whisper_engine.FasterWhisperEngine("a-model", device="cpu")
    assert hasattr(kind.__call__, "__wrapped__")
