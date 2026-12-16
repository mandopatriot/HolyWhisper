"""Which OpenVINO export each directory holds: turbo by default, large-v3 when it was asked for, never into a custom directory."""

from unittest import mock

import pytest

from modules.core import model_provisioning


@pytest.mark.parametrize(
    ("directory", "export"),
    [
        (
            "/app/model_cache/whisper-openvino-turbo",
            ("OpenVINO/whisper-large-v3-turbo-fp16-ov", "0250c28d68c7c10d6b5cb39707e876c0c66ab6f8"),
        ),
        ("/app/model_cache/whisper-openvino", ("OpenVINO/whisper-large-v3-fp16-ov", "220761e60602a5ca694c409d5f424563b75d6820")),
        ("/models/whisper-openvino", ("OpenVINO/whisper-large-v3-fp16-ov", "220761e60602a5ca694c409d5f424563b75d6820")),
        ("/data/my-own-ir", None),
    ],
    ids=["turbo", "large-v3-cache", "legacy-large-v3", "custom"],
)
def test_each_openvino_directory_gets_its_own_export(directory, export):
    """A purged large-v3 directory is refilled with large-v3, never turbo; a custom one is never downloaded into."""
    assert model_provisioning.ov_export_for(directory) == export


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
    ],
    ids=["turbo", "large-v3"],
)
def test_each_directory_downloads_its_export_at_its_revision(monkeypatch, tmp_path, subdir, repo, revision):
    """The download asks for the directory's export at its pinned revision, the default's included."""
    hub = mock.MagicMock()
    monkeypatch.setattr(model_provisioning.importlib, "import_module", lambda name: hub)
    monkeypatch.setattr(model_provisioning.model_integrity, "download_with_integrity_retry", lambda download_fn, **_: download_fn() or True)
    target = tmp_path / subdir
    assert model_provisioning.ensure_openvino_whisper(str(target))
    hub.snapshot_download.assert_called_once_with(repo_id=repo, revision=revision, local_dir=str(target), max_workers=4)
