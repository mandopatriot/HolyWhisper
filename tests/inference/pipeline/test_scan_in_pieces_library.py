"""The scan in pieces against faster-whisper's own, with its real detector and reader. Only where the library is installed."""

import wave

import numpy as np
import pytest

from modules.inference.pipeline import scan_in_pieces


@pytest.mark.parametrize(("rate", "channels", "seconds"), [(16000, 1, 330.0), (44100, 2, 20.3), (16000, 1, 0.02)])
def test_the_same_as_the_library(monkeypatch, tmp_path, rate, channels, seconds):
    """More than one piece, a sound that has to be converted, and one shorter than a window."""
    pytest.importorskip("faster_whisper.feature_extractor")  # conftest's stand-in for the library hasn't got it
    detector, reader = pytest.importorskip("faster_whisper.vad"), pytest.importorskip("faster_whisper.audio")
    whole = getattr(detector.SileroVADModel.__call__, "__wrapped__", detector.SileroVADModel.__call__)
    monkeypatch.setattr(detector.SileroVADModel, "__call__", whole)
    at = np.arange(int(rate * seconds)) / rate
    loud = 0.4 * np.sin(2 * np.pi * 140 * at) * np.sign(np.sin(2 * np.pi * 900 * at)) * (np.sin(at) > 0)
    sound = loud + np.random.default_rng(7).normal(0, 0.01, len(at))
    path = str(tmp_path / "sound.wav")
    with wave.open(path, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(np.repeat((sound * 32767).astype("<i2"), channels).tobytes())

    samples = reader.decode_audio(path, sampling_rate=16000)
    expected = detector.get_vad_model()(np.pad(samples, (0, 512 - len(samples) % 512)))
    film = scan_in_pieces.hear(detector, reader, path)
    assert detector.SileroVADModel.__call__ is not whole
    assert len(film) == len(samples)
    np.testing.assert_array_equal(film.values, expected)
    assert detector.get_speech_timestamps(film) == detector.get_speech_timestamps(samples)
