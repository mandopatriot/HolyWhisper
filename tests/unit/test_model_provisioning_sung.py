"""Provisioning of the two SUNG_LINES models: when startup fetches them, and that each is one pinned file."""

import hashlib
import pathlib
import re
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import model_provisioning


@pytest.fixture(autouse=True)
def reset_provisioning_state():
    """Provisioning state is module-global; reset it around every test."""
    model_provisioning.MODEL_READY.clear()
    model_provisioning.PROVISION_COMPLETE.clear()
    model_provisioning.PROVISION_STARTED.clear()
    yield
    model_provisioning.MODEL_READY.clear()
    model_provisioning.PROVISION_COMPLETE.clear()
    model_provisioning.PROVISION_STARTED.clear()


def _config(**overrides):
    """A config double for a FASTER-WHISPER host."""
    base = {
        "ASR_ENGINE": "FASTER-WHISPER",
        "MODEL_ID": "/app/model_cache/whisper",
        "OV_MODEL_PATH": "/app/model_cache/whisper-openvino",
        "UVR_MODEL_DIR": "/app/model_cache/preprocessing_models",
        "PERSISTENT_TEMP_DIR": "/tmp/whisper",
        "OV_CACHE_DIR": "/app/model_cache",
        "ENABLE_VOCAL_SEPARATION": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture(name="sung_folder")
def _sung_folder(tmp_path, monkeypatch):
    """The cache's own folder for these models: only there is a damaged one deleted."""
    monkeypatch.setattr("modules.core.config.OV_CACHE_DIR", str(tmp_path))
    (tmp_path / "sung_models").mkdir()
    return tmp_path / "sung_models"


class TestSungLinesModels:
    """The two SUNG_LINES models: when they are fetched at startup, and that each is one pinned file."""

    @pytest.mark.parametrize(
        ("mode", "isolates", "drops", "with_voice"),
        [
            ("auto", True, True, True),
            ("auto", True, False, False),
            ("auto", False, True, None),
            ("always", False, True, False),
            ("always", True, True, False),
            ("never", True, True, None),
        ],
    )
    def test_startup_fetches_only_the_models_every_request_would_use(self, mode, isolates, drops, with_voice):
        """``always``: the tagger alone. ``auto`` isolating by default: the tagger, plus the voice model only to drop. Else none."""
        with (
            mock.patch.object(model_provisioning.config_sung, "SUNG_LINES", mode),
            mock.patch.object(model_provisioning.config_sung, "SUNG_LINES_DROP_BACKGROUND", drops),
            mock.patch.object(model_provisioning, "ensure_ct2_whisper", return_value=True),
            mock.patch.object(model_provisioning, "ensure_uvr_model", return_value=True),
            mock.patch.object(model_provisioning, "ensure_sung_models", return_value=True) as ensure,
        ):
            assert model_provisioning.provision_models(_config(ENABLE_VOCAL_SEPARATION=isolates)) is True
        if with_voice is None:
            ensure.assert_not_called()
        else:
            ensure.assert_called_once_with("/app/model_cache/sung_models", with_voice)

    def test_a_failed_download_fails_provisioning_like_any_other_model(self):
        """The gate opens with the error recorded."""
        with (
            mock.patch.object(model_provisioning.config_sung, "SUNG_LINES", "always"),
            mock.patch.object(model_provisioning, "ensure_ct2_whisper", return_value=True),
            mock.patch.object(model_provisioning, "ensure_sung_models", return_value=False),
        ):
            assert model_provisioning.provision_models(_config()) is False
        assert model_provisioning.get_progress()["error"] == "Could not provision Sung lines"

    def test_both_files_are_ensured_and_the_second_is_skipped_when_the_first_fails(self):
        """Tagger first, then the voice model."""
        with mock.patch.object(model_provisioning, "ensure_pinned_file", return_value=True) as ensure:
            assert model_provisioning.ensure_sung_models("/cache/sung_models") is True
        assert [call.args for call in ensure.call_args_list] == [
            ("/cache/sung_models", model_provisioning.SUNG_TAGGER),
            ("/cache/sung_models", model_provisioning.SUNG_VOICE),
        ]
        with mock.patch.object(model_provisioning, "ensure_pinned_file", return_value=False) as ensure:
            assert model_provisioning.ensure_sung_models("/cache/sung_models") is False
        assert ensure.call_count == 1

    def test_without_the_voice_model_only_the_tagger_is_ensured(self):
        """What ``always`` asks for at startup."""
        with mock.patch.object(model_provisioning, "ensure_pinned_file", return_value=True) as ensure:
            assert model_provisioning.ensure_sung_models("/cache/sung_models", with_voice=False) is True
        ensure.assert_called_once_with("/cache/sung_models", model_provisioning.SUNG_TAGGER)

    @pytest.mark.parametrize(
        ("asset", "name", "address"),
        [
            (
                model_provisioning.SUNG_TAGGER,
                "MobileNetV2_mAP=0.383.pth",
                "https://zenodo.org/api/records/3987831/files/MobileNetV2_mAP=0.383.pth/content",
            ),
            (
                model_provisioning.SUNG_VOICE,
                "voxceleb_resnet34_LM.onnx",
                "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/"
                "f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx",
            ),
        ],
    )
    def test_each_model_is_one_file_at_its_own_address_with_a_sha256(self, asset, name, address):
        """The tagger at its Zenodo record, the voice model at a fixed Hugging Face revision; a 64-digit hex digest each."""
        assert asset[:2] == (name, address)
        assert re.fullmatch(r"[0-9a-f]{64}", asset[2])
        assert model_provisioning.SUNG_TAGGER[2] != model_provisioning.SUNG_VOICE[2]

    def test_a_file_already_there_with_the_right_digest_is_not_downloaded(self, tmp_path):
        """A warm start costs one checksum."""
        content = b"weights"
        asset = ("model.bin", "https://example.invalid/model.bin", hashlib.sha256(content).hexdigest())
        (tmp_path / "model.bin").write_bytes(content)
        with mock.patch.object(model_provisioning, "_stream_to_file") as stream:
            assert model_provisioning.ensure_pinned_file(str(tmp_path), asset) is True
        stream.assert_not_called()

    def test_a_file_with_the_wrong_digest_is_replaced_by_the_pinned_download(self, sung_folder):
        """A stale or damaged file is purged and fetched again."""
        content = b"weights"
        asset = (model_provisioning.SUNG_VOICE[0], "https://example.invalid/model.bin", hashlib.sha256(content).hexdigest())
        target = sung_folder / asset[0]
        target.write_bytes(b"something else")

        def download(url, target_file, expected_sha256):
            assert (url, expected_sha256) == (asset[1], asset[2])
            pathlib.Path(target_file).write_bytes(content)

        with mock.patch.object(model_provisioning, "_stream_to_file", side_effect=download) as stream:
            assert model_provisioning.ensure_pinned_file(str(sung_folder), asset) is True
        assert stream.call_count == 1 and target.read_bytes() == content

    def test_a_download_that_does_not_match_is_refused(self, sung_folder):
        """Two attempts, both the wrong bytes: nothing is left in place and the answer is no."""
        asset = (model_provisioning.SUNG_VOICE[0], "https://example.invalid/model.bin", hashlib.sha256(b"weights").hexdigest())

        def download(_url, target_file, _sha256):
            pathlib.Path(target_file).write_bytes(b"tampered")

        with mock.patch.object(model_provisioning, "_stream_to_file", side_effect=download) as stream:
            assert model_provisioning.ensure_pinned_file(str(sung_folder), asset) is False
        assert stream.call_count == 2 and not (sung_folder / asset[0]).exists()
