"""Only the models this server downloaded may be deleted: anything else can be its owner's only copy."""

import importlib
import os
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import model_integrity, model_ownership, model_provisioning

SNAPSHOT = "models--Systran--faster-whisper-medium/snapshots/08e178d4"


@pytest.fixture(name="cache")
def _cache(tmp_path, monkeypatch):
    """An empty model cache."""
    cache = tmp_path / "model_cache"
    cache.mkdir()
    monkeypatch.setattr(importlib.import_module("modules.core.config"), "OV_CACHE_DIR", str(cache))
    return cache


def _damaged(folder, downloaded=False):
    """A model folder that fails every check, with the hub's download records when ``downloaded``."""
    folder.mkdir(parents=True)
    (folder / "model.bin").write_bytes(b"weights")
    if downloaded:
        (folder / ".cache" / "huggingface").mkdir(parents=True)
    return folder


@pytest.mark.parametrize(
    "name",
    ["whisper", "whisper-turbo", "whisper-openvino", "whisper-openvino-turbo", "whisper-openvino-medium", "nemo/nemo-parakeet-tdt-0.6b-v3"],
)
def test_a_damaged_download_of_the_server_is_deleted(cache, name):
    """The retry needs it gone: a hub download takes the files that are there for good ones."""
    folder = _damaged(cache / name, downloaded=True)
    assert model_integrity.purge_corrupted_path(folder) is True
    assert not folder.exists()


def test_a_damaged_hub_snapshot_is_deleted_and_its_weights_stay(cache):
    """What a repository in ASR_MODEL is downloaded as: links to files the hub keeps elsewhere."""
    snapshot, blob = cache / SNAPSHOT, cache / "models--Systran--faster-whisper-medium" / "blobs" / "9f1e"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"weights")
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").symlink_to(blob)
    assert model_integrity.purge_corrupted_path(snapshot) is True
    assert not snapshot.exists()
    assert blob.exists()


@pytest.mark.parametrize(
    "name",
    [
        f"preprocessing_models/{model_provisioning.UVR_MODEL}",
        f"sung_models/{model_provisioning.SUNG_TAGGER[0]}",
        f"sung_models/{model_provisioning.SUNG_VOICE[0]}",
    ],
)
def test_a_damaged_model_file_of_the_server_is_deleted(cache, name):
    """The vocal isolation and sung-lines models are single files."""
    (cache / name).parent.mkdir()
    (cache / name).write_bytes(b"cut short")
    assert model_integrity.purge_corrupted_path(cache / name) is True
    assert not (cache / name).exists()


@pytest.mark.parametrize(
    "name",
    ["my-model", "whisper", "whisper-openvino-turbo", "Systran/faster-whisper-medium", "nemo/my-model", SNAPSHOT, "../whisper"],
)
def test_a_folder_somebody_made_stays(cache, name, caplog):
    """In the cache or beside it, and also under a name the server uses: without the hub's records it isn't a download."""
    folder = _damaged(cache / name)
    assert model_integrity.purge_corrupted_path(folder, "Whisper model") is False
    assert (folder / "model.bin").read_bytes() == b"weights"
    assert "didn't download it" in caplog.text


@pytest.mark.parametrize("name", ["my-model", "../whisper", "nemo/my-model"])
def test_a_folder_somebody_downloaded_stays(cache, name):
    """The hub's records alone don't make it the server's: ``hf download --local-dir`` writes them too."""
    folder = _damaged(cache / name, downloaded=True)
    assert model_integrity.purge_corrupted_path(folder) is False
    assert (folder / "model.bin").exists()


def test_a_file_somebody_added_stays(cache):
    """VOCAL_SEPARATION_MODEL may name a file the operator put beside the server's own."""
    own = cache / "preprocessing_models" / "my-voice-model.onnx"
    own.parent.mkdir()
    own.write_bytes(b"weights")
    assert model_integrity.purge_corrupted_path(own) is False
    assert own.exists()


@pytest.mark.parametrize("link", ["whisper", "nemo", "models--Systran--faster-whisper-medium"])
def test_a_link_in_the_cache_leads_nowhere(cache, tmp_path, link):
    """The folder at the other end is somebody else's, whatever the link in the cache is called."""
    below = {"nemo": "nemo-parakeet-tdt-0.6b-v3", "models--Systran--faster-whisper-medium": "snapshots/08e178d4"}.get(link, "")
    target = _damaged(tmp_path / "models" / below, downloaded=True)
    (cache / link).symlink_to(tmp_path / "models")
    assert model_integrity.purge_corrupted_path(cache / link / below) is False
    assert (target / "model.bin").exists()


def test_a_linked_file_leads_nowhere(cache, tmp_path):
    """The same for a single file."""
    (tmp_path / "own.onnx").write_bytes(b"weights")
    link = cache / "preprocessing_models" / model_provisioning.UVR_MODEL
    link.parent.mkdir()
    link.symlink_to(tmp_path / "own.onnx")
    assert model_integrity.purge_corrupted_path(link) is False
    assert link.is_symlink()
    assert (tmp_path / "own.onnx").exists()


def test_relative_paths_and_a_linked_cache_are_still_the_cache(cache, tmp_path, monkeypatch):
    """OV_CACHE_DIR defaults to a relative path, and may itself be a link to a bigger disk."""
    (tmp_path / "linked").symlink_to(cache)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(importlib.import_module("modules.core.config"), "OV_CACHE_DIR", "./linked")
    _damaged(cache / "whisper", downloaded=True)
    assert model_ownership.is_own_download("linked/whisper")
    assert model_ownership.is_own_download("model_cache/../linked/whisper")
    assert not model_ownership.is_own_download("models/whisper")


def test_an_empty_folder_is_no_loss(cache):
    """A download that failed before its first file leaves one, and refusing it would block every later start."""
    (cache / "whisper").mkdir()
    assert model_ownership.is_own_download(cache / "whisper")


@pytest.mark.parametrize("name", ["whisper", "../my-model"])
def test_nothing_is_downloaded_into_a_folder_somebody_made(cache, name, caplog):
    """The start-up check says what is missing, then leaves the folder to its owner."""
    folder = _damaged(cache / name)
    os.truncate(folder / "model.bin", model_integrity.MIN_CT2_BIN_BYTES)
    download = mock.Mock()
    assert model_integrity.download_with_integrity_retry(download, model_integrity.verify_ct2_model_dir, folder) is False
    download.assert_not_called()
    assert [entry.name for entry in folder.iterdir()] == ["model.bin"]
    assert "is missing config.json" in caplog.text


def test_a_damaged_file_says_so(tmp_path, caplog):
    """Only the size was logged, so a file with the right size and other contents was refused without a reason."""
    (tmp_path / "model.onnx").write_bytes(b"other contents")
    assert model_integrity.verify_file_sha256(tmp_path / "model.onnx", "0" * 64) is False
    assert "expected sha256" in caplog.text


def test_a_folder_in_asr_model_needs_no_download_and_the_rest_still_runs(tmp_path):
    """Its path was looked up on the hub, "Model provisioning failed for Whisper" followed, and UVR was never fetched."""
    config = SimpleNamespace(
        ASR_ENGINE="FASTER-WHISPER",
        MODEL_ID=str(tmp_path),
        OV_CACHE_DIR="/app/model_cache",
        CT2_CACHE_DIR="/app/model_cache/whisper",
        OV_MODEL_PATH="/app/model_cache/whisper-openvino",
        UVR_MODEL_DIR="/app/model_cache/preprocessing_models",
        PERSISTENT_TEMP_DIR="/tmp/whisper",
        ENABLE_VOCAL_SEPARATION=True,
    )
    with (
        mock.patch.object(model_provisioning, "ensure_ct2_whisper", return_value=False) as whisper,
        mock.patch.object(model_provisioning, "ensure_sung_models", return_value=True),
        mock.patch.object(model_provisioning, "ensure_uvr_model", return_value=True) as uvr,
    ):
        assert model_provisioning.provision_models(config) is True
    whisper.assert_not_called()
    uvr.assert_called_once()
