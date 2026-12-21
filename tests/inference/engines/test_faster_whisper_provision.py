"""A missing CT2 weights directory is provisioned or refused before WhisperModel sees it."""

import os
from unittest import mock

import pytest

from modules.inference.engines import faster_whisper_engine as fwe


def test_a_repo_id_goes_to_whisper_model_as_is():
    assert fwe._ensure_ct2_weights("Systran/faster-whisper-large-v3") == "Systran/faster-whisper-large-v3"


def test_a_missing_default_cache_dir_is_provisioned_before_the_load(tmp_path):
    cache = str(tmp_path / "whisper")

    def _download(target, repo):
        os.makedirs(target)
        assert repo == "Systran/faster-whisper-large-v3"

    with (
        mock.patch.object(fwe.config, "CT2_CACHE_DIR", cache),
        mock.patch.object(fwe.config, "CT2_REPO_ID", "Systran/faster-whisper-large-v3"),
        mock.patch.object(fwe.model_provisioning, "ensure_ct2_whisper", side_effect=_download) as ensure,
        mock.patch.object(fwe.model_integrity, "verify_ct2_model_dir", return_value=True),
    ):
        assert fwe._ensure_ct2_weights(cache) == cache
    ensure.assert_called_once()


def test_a_provisioning_that_leaves_no_weights_raises_plainly(tmp_path):
    cache = str(tmp_path / "whisper")
    with (
        mock.patch.object(fwe.config, "CT2_CACHE_DIR", cache),
        mock.patch.object(fwe.model_provisioning, "ensure_ct2_whisper", return_value=False),
        mock.patch.object(fwe.model_integrity, "verify_ct2_model_dir", return_value=False),
        pytest.raises(RuntimeError, match="missing"),
    ):
        fwe._ensure_ct2_weights(cache)


def test_a_missing_custom_dir_is_not_downloaded_into(tmp_path):
    with (
        mock.patch.object(fwe.config, "CT2_CACHE_DIR", str(tmp_path / "whisper")),
        mock.patch.object(fwe.model_provisioning, "ensure_ct2_whisper") as ensure,
        pytest.raises(RuntimeError, match="missing"),
    ):
        fwe._ensure_ct2_weights(str(tmp_path / "my-model"))
    ensure.assert_not_called()


def test_an_openvino_dir_is_refused(tmp_path):
    with (
        mock.patch.object(fwe.model_integrity, "verify_openvino_model_dir", return_value=True),
        pytest.raises(RuntimeError, match="OpenVINO"),
    ):
        fwe._ensure_ct2_weights(str(tmp_path))


def test_an_existing_ct2_dir_is_loaded_as_is(tmp_path):
    with mock.patch.object(fwe.model_integrity, "verify_openvino_model_dir", return_value=False):
        assert fwe._ensure_ct2_weights(str(tmp_path)) == str(tmp_path)


def test_a_file_where_the_weights_should_be_is_refused(tmp_path):
    weights = tmp_path / "whisper"
    weights.write_text("not a model", encoding="utf-8")
    with (
        mock.patch.object(fwe.config, "CT2_CACHE_DIR", str(weights)),
        mock.patch.object(fwe.model_provisioning, "ensure_ct2_whisper") as ensure,
        pytest.raises(RuntimeError, match="directory"),
    ):
        fwe._ensure_ct2_weights(str(weights))
    ensure.assert_not_called()


def test_a_relative_missing_cache_dir_is_provisioned(tmp_path, monkeypatch):
    """A relative OV_CACHE_DIR gives a relative CT2_CACHE_DIR, which is still the cache, not a repo id."""
    monkeypatch.chdir(tmp_path)

    def _download(target, _repo):
        os.makedirs(target)

    with (
        mock.patch.object(fwe.config, "CT2_CACHE_DIR", "model_cache/whisper"),
        mock.patch.object(fwe.model_provisioning, "ensure_ct2_whisper", side_effect=_download) as ensure,
        mock.patch.object(fwe.model_integrity, "verify_ct2_model_dir", return_value=True),
    ):
        assert fwe._ensure_ct2_weights("model_cache/whisper") == "model_cache/whisper"
    ensure.assert_called_once()


def test_a_relative_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "weights.bin").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="directory"):
        fwe._ensure_ct2_weights("weights.bin")
