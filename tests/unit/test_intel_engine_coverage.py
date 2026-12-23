"""Tests to increase coverage for modules/inference/intel_engine.py."""

import importlib
import os
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from modules.core import model_integrity
from modules.inference.engines import intel_engine


def _sparse_file(path, size: int) -> None:
    """Create ``path`` reporting ``size`` bytes without allocating them."""
    path.touch()
    os.truncate(path, size)


def test_find_split_points_no_speech():
    """Test find_split_points when there are no speech timestamps."""
    audio_len = 950.0  # seconds
    speech_ts = []
    splits = intel_engine.find_split_points(audio_len, speech_ts, target_chunk_len=300.0)
    assert splits == [0.0, 300.0, 600.0, 900.0, 950.0]


def test_find_split_points_with_gaps():
    """Test find_split_points with speech timestamps and gaps."""
    audio_len = 1000.0
    speech_ts = [
        {"start": 10.0, "end": 50.0},
        {"start": 200.0, "end": 250.0},
        {"start": 400.0, "end": 450.0},
        {"start": 700.0, "end": 750.0},
    ]
    splits = intel_engine.find_split_points(audio_len, speech_ts, target_chunk_len=300.0)
    assert splits[0] == 0.0
    assert splits[-1] == audio_len
    assert len(splits) >= 4


def test_sanitize_audio_converts_and_contiguity():
    """Test _prepare_transcription_audio flattening and converting type/contiguity."""
    data = [0, 1, 2]
    func = getattr(intel_engine.IntelWhisperEngine, "_prepare_transcription_audio")
    arr = func(None, data)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.flags["C_CONTIGUOUS"]
    data2 = [[1, 2], [3, 4]]
    arr2 = func(None, data2)
    assert arr2.shape == (4,)


def test_apply_vad_no_speech_returns_zeros():
    """Test apply_vad when VAD results in no speech segment."""
    dummy_audio = np.arange(16000 * 2, dtype=np.float32)
    with mock.patch.object(intel_engine, "vad") as mock_vad:
        mock_vad.get_speech_timestamps.return_value = []
        engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)
        result = engine.apply_vad(dummy_audio, vad_filter=True)
        assert np.array_equal(result, np.zeros_like(dummy_audio))
        mock_vad.get_speech_timestamps.assert_called_once()


def test_unload_clears_pipeline():
    """Test unload clears pipeline instance and calls garbage collection."""
    engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)
    engine.pipeline = mock.MagicMock()
    engine.device = "NPU"
    with mock.patch.object(intel_engine, "gc") as mock_gc:
        getattr(engine, "unload")()
        assert engine.pipeline is None
        mock_gc.collect.assert_called_once()


def test_detect_language_error_path():
    """Test detect_language error path returns default language."""
    engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)
    dummy_pipeline = mock.MagicMock()
    dummy_pipeline.generate.side_effect = RuntimeError("boom")
    dummy_pipeline.get_generation_config.return_value = types.SimpleNamespace()
    engine.pipeline = dummy_pipeline
    lang, prob, probs = getattr(engine, "detect_language")(np.zeros(16000))
    assert lang == "en"
    assert prob == 0.0
    assert probs == [("en", 0.0)]


def test_engine_init_with_mock_pipeline(monkeypatch):
    """Test engine initialization triggers imports and WhisperPipeline call."""
    mock_genai = mock.MagicMock()
    mock_pipeline_instance = mock.MagicMock()
    mock_pipeline_instance.device = "NPU"
    mock_pipeline_instance.get_generation_config.return_value = types.SimpleNamespace()
    mock_genai.WhisperPipeline.return_value = mock_pipeline_instance

    def fake_import(name):
        """Mock importlib.import_module."""
        assert name == "openvino_genai"
        return mock_genai

    monkeypatch.setattr(importlib, "import_module", fake_import)
    engine = intel_engine.IntelWhisperEngine(model_path="/tmp/model", device="NPU")
    assert engine.pipeline == mock_pipeline_instance
    assert engine.pipeline.device == "NPU"
    getattr(engine, "unload")()


def _corrupt_download(tmp_path, monkeypatch):
    """The default export's folder in the cache, downloaded by the server and incomplete."""
    monkeypatch.setattr("modules.core.config.OV_CACHE_DIR", str(tmp_path))
    corrupt_dir = tmp_path / "whisper-openvino-turbo"
    (corrupt_dir / ".cache" / "huggingface").mkdir(parents=True)
    return corrupt_dir


_PIPELINE = mock.MagicMock()


def _whole_download(*, local_dir, **_request):
    """huggingface_hub's part: a model the verifier takes. The .bin files are sparse, sized from its own threshold."""
    folder = Path(local_dir)
    folder.mkdir()
    for part in ("encoder_model", "decoder_model"):
        (folder / f"openvino_{part}.xml").write_text("<xml/>")
        _sparse_file(folder / f"openvino_{part}.bin", model_integrity.MIN_OPENVINO_BIN_BYTES + 1)
    for part in ("tokenizer", "detokenizer"):
        (folder / f"openvino_{part}.xml").write_text("<xml/>")
        (folder / f"openvino_{part}.bin").write_bytes(b"x" * 10)
    (folder / "generation_config.json").write_text('{"max_length": 448}')


@pytest.mark.parametrize(
    ("download", "loads", "works"),
    [
        (_whole_download, [RuntimeError("Invalid model format"), _PIPELINE], True),
        (_whole_download, [RuntimeError("Invalid model format"), RuntimeError("still broken")], False),
        (OSError("no network"), [RuntimeError("Invalid model format")], False),
    ],
)
def test_a_damaged_model_is_fetched_again_and_loaded_once_more(tmp_path, monkeypatch, download, loads, works):
    """Only the network is made up here. Without new weights there's no second try, and the first error is the one that counts."""
    folder = _corrupt_download(tmp_path, monkeypatch)
    (folder / "openvino_encoder_model.xml").write_text("<xml/>")  # and no .bin files
    library = mock.MagicMock()
    library.WhisperPipeline.side_effect = loads
    library.snapshot_download.side_effect = download
    with mock.patch("importlib.import_module", return_value=library):
        if works:
            assert intel_engine.IntelWhisperEngine(model_path=str(folder), device="NPU").pipeline is _PIPELINE
        else:
            with pytest.raises(RuntimeError, match="Invalid model format"):
                intel_engine.IntelWhisperEngine(model_path=str(folder), device="NPU")
    assert library.WhisperPipeline.call_count == len(loads)
    assert model_integrity.verify_openvino_model_dir(folder) is (download is _whole_download)
    assert folder.exists() is (download is _whole_download), "the damaged one is gone in any case"
