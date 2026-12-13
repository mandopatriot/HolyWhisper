"""voice_embedder: Kaldi filterbank parity, the voiced part of a segment, and the embedding call."""

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from modules.inference.pipeline import voice_embedder
from tests.inference.pipeline import sung_reference

_REFERENCE = Path(__file__).resolve().parents[2] / "fixtures" / "sung_models" / "fbank_reference.npz"


def _session(vector=None):
    """A session double that answers with ``vector`` (1..256 by default)."""
    session = mock.MagicMock()
    session.run.return_value = [np.array([vector if vector is not None else np.arange(1.0, 257.0)])]
    return session


def _tone(seconds, level=0.1):
    """A 200 Hz tone at 16 kHz."""
    return (level * np.sin(2 * np.pi * 200 * np.arange(int(seconds * 16000)) / 16000.0)).astype(np.float32)


def test_the_filterbank_matches_kaldi():
    """98 frames of 80 log mel energies for one second, against kaldi-native-fbank."""
    reference = np.load(_REFERENCE)["fbank"]
    features = voice_embedder.fbank(sung_reference.voice_wave())
    assert features.shape == reference.shape == (98, 80) and features.dtype == np.float32
    assert np.abs(features - reference).max() < 1e-3


def test_audio_shorter_than_one_frame_has_no_features():
    """399 samples is no frame; 400 is one."""
    assert voice_embedder.fbank(np.zeros(399, dtype=np.float32)).shape == (0, 80)
    assert voice_embedder.fbank(np.zeros(400, dtype=np.float32)).shape == (1, 80)


def test_the_mel_bank_is_kaldis_80_triangles_from_20_hz():
    """Shape, range, empty edges, and peaks rising from 31 Hz to 7750 Hz."""
    bank = voice_embedder._MEL_BANK
    assert bank.shape == (80, 257)
    assert (bank >= 0).all() and bank.max() <= 1.0
    assert bank[:, 0].sum() == 0 and bank[:, 256].sum() == 0  # nothing at 0 Hz or at Nyquist
    peaks = bank.argmax(axis=1)
    assert (np.diff(peaks) >= 0).all() and peaks[0] == 1 and peaks[-1] == 248  # 31 Hz up to 7750 Hz


def test_voiced_keeps_only_the_frames_above_the_level():
    """One second of tone, then one of near silence: only the tone's frames are kept."""
    stem = np.concatenate([_tone(1.0), _tone(1.0, level=1e-4)])
    voice = voice_embedder.voiced(stem, 0.0, 2.0)
    assert len(voice) == 16000 and np.abs(voice).max() == pytest.approx(0.1, abs=0.001)


def test_voiced_reaches_a_little_past_the_segment_and_stops_at_ten_seconds():
    """0.3 s either side, clipped to the audio, at most 10 s."""
    stem = _tone(30.0)
    assert len(voice_embedder.voiced(stem, 5.0, 6.0)) == 1.6 * 16000  # 0.3 s either side
    assert len(voice_embedder.voiced(stem, 0.0, 0.5)) == 0.8 * 16000  # clipped at the start of the audio
    assert len(voice_embedder.voiced(stem, 0.0, 25.0)) == 10 * 16000
    assert len(voice_embedder.voiced(stem, 40.0, 41.0)) == 0  # past the end


def test_an_embedding_is_the_unit_vector_of_the_models_answer():
    """Length one, direction unchanged."""
    session = _session()
    voices = voice_embedder.embed(_tone(3.0), [{"start": 0.5, "end": 2.5}], session)
    assert voices.shape == (1, 256)
    assert np.linalg.norm(voices[0]) == pytest.approx(1.0)
    assert voices[0, 255] / voices[0, 0] == pytest.approx(256.0)


def test_the_model_gets_mean_normalised_filterbank_frames():
    """(1, frames, 80) float32 under the input name ``feats``, each mel bin averaging zero."""
    session = _session()
    voice_embedder.embed(_tone(3.0), [{"start": 0.5, "end": 2.5}], session)
    outputs, feeds = session.run.call_args.args
    features = feeds["feats"]
    assert outputs is None and features.dtype == np.float32
    assert features.shape == (1, 258, 80)  # 2.6 s of voice
    assert np.abs(features.mean(axis=1)).max() < 1e-4


def test_a_segment_with_under_a_second_of_voice_gets_no_embedding():
    """Too short, silent, or missing its end: a row of NaN, and the model is not asked."""
    session = _session()
    stem = np.concatenate([_tone(2.0), np.zeros(16000 * 4, dtype=np.float32)])
    segments = [{"start": 0.0, "end": 0.2}, {"start": 3.0, "end": 5.0}, {"start": 0.1}, {"start": 0.0, "end": 2.0}]
    voices = voice_embedder.embed(stem, segments, session)
    assert np.isnan(voices[:3]).all() and not np.isnan(voices[3]).any()
    assert session.run.call_count == 1


def test_no_segments_is_an_empty_array():
    """Zero rows of 256."""
    assert voice_embedder.embed(_tone(1.0), [], _session()).shape == (0, 256)


def test_the_session_runs_on_the_cpu():
    """onnxruntime is imported lazily and given the CPU provider only."""
    runtime = mock.MagicMock()
    with mock.patch.object(voice_embedder.importlib, "import_module", return_value=runtime) as importer:
        session = voice_embedder.open_session("/models/voice.onnx")
    importer.assert_called_once_with("onnxruntime")
    runtime.InferenceSession.assert_called_once_with("/models/voice.onnx", providers=["CPUExecutionProvider"])
    assert session is runtime.InferenceSession.return_value


def test_the_pause_hook_runs_every_fifty_segments():
    """120 segments: after the 50th and the 100th, whether or not they had a voice."""
    pause = mock.Mock()
    segments = [{"start": 0.0, "end": 2.0}] * 60 + [{"start": 0.0, "end": 0.1}] * 60
    voices = voice_embedder.embed(_tone(3.0), segments, _session(), pause)
    assert pause.call_count == 2
    assert not np.isnan(voices[:60]).any() and np.isnan(voices[60:]).all()
