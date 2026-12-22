"""A load that fails never costs an operator the model folder they pointed ASR_MODEL at."""

import importlib
from unittest import mock

import pytest

from modules.inference.engines import faster_whisper_engine, intel_engine


@pytest.fixture(name="cache")
def _cache(tmp_path, monkeypatch):
    """An empty model cache."""
    monkeypatch.setattr(importlib.import_module("modules.core.config"), "OV_CACHE_DIR", str(tmp_path / "model_cache"))
    return tmp_path / "model_cache"


def _own_folder(folder, name):
    """A model folder with one file, which no check calls complete."""
    folder.mkdir(parents=True)
    (folder / name).write_bytes(b"weights")
    return folder


def _load_faster_whisper(model_id, cache):
    """Load ``model_id`` on a GPU without the memory for it; returns how often the load was tried."""
    library = mock.MagicMock()
    library.WhisperModel.side_effect = RuntimeError("CUDA failed with error out of memory")
    with mock.patch("importlib.import_module", return_value=library), pytest.raises(RuntimeError, match="out of memory"):
        faster_whisper_engine.FasterWhisperEngine(model_id, device="cuda", download_root=str(cache))
    return library.WhisperModel.call_count


def test_faster_whisper_keeps_the_folder_in_asr_model(cache, tmp_path):
    """Any failed load deleted it when a file on the server's list was missing."""
    folder = _own_folder(tmp_path / "my-model", "model.bin")
    assert _load_faster_whisper(str(folder), cache) == 1
    assert (folder / "model.bin").exists()


def test_faster_whisper_keeps_a_folder_named_like_the_repository(cache):
    """A repository id is also looked up as a folder in the cache, and a folder there was made by hand."""
    folder = _own_folder(cache / "Systran" / "faster-whisper-medium", "model.bin")
    assert _load_faster_whisper("Systran/faster-whisper-medium", cache) == 1, "nothing changed, so there is nothing to try again"
    assert (folder / "model.bin").exists()


@pytest.mark.usefixtures("cache")
def test_intel_whisper_keeps_the_folder_in_asr_model(tmp_path):
    """The same for an OpenVINO export of the operator's own, which the server can't download again."""
    folder = _own_folder(tmp_path / "my-openvino-model", "openvino_encoder_model.bin")
    genai = mock.MagicMock()
    genai.WhisperPipeline.side_effect = RuntimeError("Invalid model format")
    with mock.patch("importlib.import_module", return_value=genai), pytest.raises(RuntimeError, match="Invalid model format"):
        intel_engine.IntelWhisperEngine(model_path=str(folder), device="GPU")
    assert (folder / "openvino_encoder_model.bin").exists()
    assert genai.WhisperPipeline.call_count == 1
