"""Which OpenVINO export each directory holds: turbo by default, large-v3 when it was asked for, never into a custom directory."""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import model_provisioning


@pytest.fixture(autouse=True)
def _reset_provisioning_state():
    """Provisioning state is module-global; reset it around every test."""
    for event in (model_provisioning.MODEL_READY, model_provisioning.PROVISION_COMPLETE, model_provisioning.PROVISION_STARTED):
        event.clear()
    yield
    for event in (model_provisioning.MODEL_READY, model_provisioning.PROVISION_COMPLETE, model_provisioning.PROVISION_STARTED):
        event.clear()


CONFIG = SimpleNamespace(
    OV_CACHE_DIR="/app/model_cache",
    OV_MODEL_BAKED="/app/system_models/whisper-openvino-turbo",
    OV_MODEL_LEGACY="/models/whisper-openvino",
)


@pytest.mark.parametrize(
    ("directory", "export"),
    [
        (
            "/app/model_cache/whisper-openvino-turbo",
            ("OpenVINO/whisper-large-v3-turbo-fp16-ov", "0250c28d68c7c10d6b5cb39707e876c0c66ab6f8"),
        ),
        ("/app/model_cache/whisper-openvino", ("OpenVINO/whisper-large-v3-fp16-ov", "220761e60602a5ca694c409d5f424563b75d6820")),
        ("/app/model_cache/whisper-openvino-medium", ("OpenVINO/whisper-medium-fp16-ov", "eddc8397f55af66a5c4e411893e1b21caf187f0b")),
        ("/models/whisper-openvino", ("OpenVINO/whisper-large-v3-fp16-ov", "220761e60602a5ca694c409d5f424563b75d6820")),
        (
            "/app/system_models/whisper-openvino-turbo",
            ("OpenVINO/whisper-large-v3-turbo-fp16-ov", "0250c28d68c7c10d6b5cb39707e876c0c66ab6f8"),
        ),
        ("/data/my-own-ir", None),
        ("/data/whisper-openvino", None),
    ],
    ids=["turbo", "large-v3-cache", "medium-cache", "legacy-large-v3", "baked-turbo", "custom", "custom-named-like-the-cache"],
)
def test_each_openvino_directory_gets_its_own_export(directory, export):
    """By full path: a purged large-v3 directory gets large-v3, never turbo; a custom one, whatever its name, gets nothing."""
    assert model_provisioning.ov_export_for(directory, CONFIG) == export


def test_a_custom_openvino_directory_is_not_downloaded_into(monkeypatch):
    """Recovery of an operator's own IR fails visibly rather than overwriting it with a default."""
    download = mock.Mock()
    monkeypatch.setattr(model_provisioning.model_integrity, "download_with_integrity_retry", download)
    assert model_provisioning.ensure_openvino_whisper("/data/my-own-ir") is False
    download.assert_not_called()


@pytest.mark.parametrize(
    ("subdir", "repo", "revision"),
    [
        ("whisper-openvino-turbo", "OpenVINO/whisper-large-v3-turbo-fp16-ov", "0250c28d68c7c10d6b5cb39707e876c0c66ab6f8"),
        ("whisper-openvino", "OpenVINO/whisper-large-v3-fp16-ov", "220761e60602a5ca694c409d5f424563b75d6820"),
        ("whisper-openvino-medium", "OpenVINO/whisper-medium-fp16-ov", "eddc8397f55af66a5c4e411893e1b21caf187f0b"),
    ],
    ids=["turbo", "large-v3", "medium"],
)
def test_each_directory_downloads_its_export_at_its_revision(monkeypatch, tmp_path, subdir, repo, revision):
    """The download asks for the directory's export at its pinned revision, the default's included."""
    hub = mock.MagicMock()
    # Before import_module is replaced: monkeypatch resolves this dotted name through it.
    monkeypatch.setattr("modules.core.config.OV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(model_provisioning.importlib, "import_module", lambda name: hub)
    monkeypatch.setattr(model_provisioning.model_integrity, "download_with_integrity_retry", lambda download_fn, **_: download_fn() or True)
    target = tmp_path / subdir
    assert model_provisioning.ensure_openvino_whisper(str(target))
    hub.snapshot_download.assert_called_once_with(repo_id=repo, revision=revision, local_dir=str(target), max_workers=4)


def test_a_custom_intel_model_provisions_no_openvino_export():
    """A custom ASR_MODEL on INTEL-WHISPER is the operator's: no built-in export is fetched for it."""
    config = SimpleNamespace(
        **vars(CONFIG),
        ASR_ENGINE="INTEL-WHISPER",
        OV_MODEL_PATH="/app/model_cache/whisper-openvino",
        model_id_for_engine=lambda engine: "/data/my-own-ir",
    )
    assert model_provisioning._whisper_asset_for_engine(config, "INTEL-WHISPER") is None


def _provisioning_config(**overrides):
    """A config double for provision_models, with the built-in OpenVINO paths."""
    base = {
        "ASR_ENGINE": "FASTER-WHISPER",
        "MODEL_ID": "/app/model_cache/whisper",
        "OV_MODEL_PATH": "/app/model_cache/whisper-openvino",
        "UVR_MODEL_DIR": "/app/model_cache/preprocessing_models",
        "PERSISTENT_TEMP_DIR": "/tmp/whisper",
        "ENABLE_VOCAL_SEPARATION": False,
        **vars(CONFIG),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_intel_engine_provisions_the_openvino_ir():
    """INTEL-WHISPER needs the OpenVINO IR rather than the CTranslate2 weights."""
    with (
        mock.patch.object(model_provisioning, "ensure_openvino_whisper", return_value=True) as ensure_ov,
        mock.patch.object(model_provisioning, "ensure_ct2_whisper") as ensure_ct2,
    ):
        assert model_provisioning.provision_models(_provisioning_config(ASR_ENGINE="INTEL-WHISPER")) is True

    ensure_ov.assert_called_once_with("/app/model_cache/whisper-openvino")
    ensure_ct2.assert_not_called()


def test_hybrid_host_provisions_both_weight_formats():
    """A hybrid host runs both engines, so half its pool would fail with only one model."""
    config = _provisioning_config(
        ASR_ENGINE="FASTER-WHISPER",
        HYBRID_ENGINES=True,
        MODEL_ID_BY_ENGINE={
            "FASTER-WHISPER": "/app/model_cache/whisper",
            "INTEL-WHISPER": "/app/model_cache/whisper-openvino",
        },
        engines_in_use=lambda: ["FASTER-WHISPER", "INTEL-WHISPER"],
    )

    with (
        mock.patch.object(model_provisioning, "ensure_openvino_whisper", return_value=True) as ensure_ov,
        mock.patch.object(model_provisioning, "ensure_ct2_whisper", return_value=True) as ensure_ct2,
    ):
        assert model_provisioning.provision_models(config) is True

    ensure_ct2.assert_called_once_with("/app/model_cache/whisper", "Systran/faster-whisper-large-v3")
    ensure_ov.assert_called_once_with("/app/model_cache/whisper-openvino")
