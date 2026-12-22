"""Separator loading and audio-separator ONNX patching tests.

This module hosts the subset of `test_preprocessing.py` that covers:
- separator default model loading
- audio-separator ONNX checks + safe_separate validation

Keeping these focused helps reduce per-file size.
"""

from __future__ import annotations

from unittest import mock

import pytest

from modules.inference.pipeline.preprocessing import PreprocessingManager
from modules.inference.pipeline.preprocessing import helpers as preprocessing_helpers


@pytest.fixture
def prep_manager():
    """Provide a clean PreprocessingManager instance for isolated unit tests."""
    unit = {"id": "CPU", "type": "CPU", "name": "CPU"}
    return PreprocessingManager(assigned_unit=unit)


class TestLoadSeparatorModelDefault:
    """Tests for PreprocessingManager._load_separator_model_default."""

    def test_accelerator_fallback_to_cpu_success(self, prep_manager):
        separator = mock.MagicMock()
        separator.onnx_execution_provider = [
            "ROCMExecutionProvider",
            "CPUExecutionProvider",
        ]
        call_count = 0

        def fake_load_model(model_name):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("AMD driver failure")

        separator.load_model.side_effect = fake_load_model
        prep_manager._load_separator_model_default(separator)
        assert separator.onnx_execution_provider == ["CPUExecutionProvider"]
        assert call_count == 2

    def test_cpu_load_failure_raises(self, prep_manager):
        separator = mock.MagicMock()
        separator.onnx_execution_provider = ["CPUExecutionProvider"]
        separator.load_model.side_effect = RuntimeError("CPU load failure")
        with pytest.raises(RuntimeError, match="CPU load failure"):
            prep_manager._load_separator_model_default(separator)
        assert prep_manager.separator is None


class TestAudioSeparatorPatches:
    """Tests for _patch_audio_separator_onnx_check wrappers."""

    def test_safe_download_model_files_existing_and_delegation(self, tmp_path):
        fake_cls = type("FakeSeparator", (), {})
        model_file = tmp_path / "UVR-MDX-NET-Inst_HQ_3.onnx"
        model_file.write_bytes(b"mock_onnx_bytes")

        fake_cls.is_patched = False
        fake_cls.download_model_files = None
        with (
            mock.patch("importlib.import_module") as mock_import,
            mock.patch.object(preprocessing_helpers.model_integrity, "verify_onnx_model_file", return_value=True),
        ):
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()

            instance = fake_cls()
            instance.model_file_dir = str(tmp_path)

            # Test existing valid file branch
            res = instance.download_model_files("UVR-MDX-NET-Inst_HQ_3.onnx")
            assert res[0] == "UVR-MDX-NET-Inst_HQ_3.onnx"
            assert res[3] == str(model_file)

        # Test corrupt/invalid checksum file branch (purges, then delegates to the original
        # downloader so a replacement is actually fetched). With download_model_files left
        # None the wrapper had nothing to delegate to and raised FileNotFoundError, so the
        # assertion below passed whether or not the delegation existed -- the branch that
        # matters, re-downloading after a purge, was never exercised.
        fake_cls.is_patched = False
        original_download = mock.MagicMock(return_value=("replacement", "MDX", "UVR-MDX-NET-Inst_HQ_3", "/downloaded.onnx", None))
        fake_cls.download_model_files = original_download
        with (
            mock.patch("importlib.import_module") as mock_import,
            mock.patch.object(preprocessing_helpers.model_integrity, "verify_onnx_model_file", return_value=False),
            mock.patch.object(preprocessing_helpers.model_integrity.model_ownership, "is_own_download", return_value=True),
        ):
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()

            instance2 = fake_cls()
            instance2.model_file_dir = str(tmp_path)
            assert instance2.download_model_files("UVR-MDX-NET-Inst_HQ_3.onnx")[0] == "replacement"
            assert not model_file.exists(), "the failing file must be purged before re-downloading"
            original_download.assert_called_once()

        # With no original downloader there is nothing to fall back to, and the wrapper must
        # say so rather than returning the purged path as if it were valid.
        fake_cls.is_patched = False
        fake_cls.download_model_files = None
        model_file.write_bytes(b"mock_onnx_bytes")
        with (
            mock.patch("importlib.import_module") as mock_import,
            mock.patch.object(preprocessing_helpers.model_integrity, "verify_onnx_model_file", return_value=False),
            mock.patch.object(preprocessing_helpers.model_integrity.model_ownership, "is_own_download", return_value=True),
        ):
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()

            instance2b = fake_cls()
            instance2b.model_file_dir = str(tmp_path)
            with pytest.raises(FileNotFoundError, match=r"Model file UVR-MDX-NET-Inst_HQ_3\.onnx not found"):
                instance2b.download_model_files("UVR-MDX-NET-Inst_HQ_3.onnx")
            assert not model_file.exists()

        # Test absent file branch with no original download
        fake_cls.is_patched = False
        fake_cls.download_model_files = None
        with mock.patch("importlib.import_module") as mock_import:
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()
            instance3 = fake_cls()
            instance3.model_file_dir = str(tmp_path)
            with pytest.raises(FileNotFoundError, match=r"Model file absent\.onnx not found"):
                instance3.download_model_files("absent.onnx")

    def test_safe_separate_validation(self):
        fake_cls = type("FakeSeparator", (), {})
        fake_cls.separate = mock.MagicMock(return_value=["vocals.wav"])
        with mock.patch("importlib.import_module") as mock_import:
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)

            preprocessing_helpers._patch_audio_separator_onnx_check()

        instance = fake_cls()
        assert instance.separate("/fake/path.wav") == ["vocals.wav"]

        # When orig_separate returns empty list, safe_separate raises RuntimeError
        fake_cls.is_patched = False
        fake_cls.download_model_files = mock.MagicMock()
        fake_cls.separate = mock.MagicMock(return_value=[])
        with mock.patch("importlib.import_module") as mock_import:
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()

        inst2 = fake_cls()
        with pytest.raises(RuntimeError, match="failed to process file"):
            inst2.separate("/fake/audio.wav")

    def test_hash_loader_delegates_and_defaults_only_for_hq3(self):
        """Hash metadata fallback applies only to the default UVR HQ_3 model."""
        from modules.inference.pipeline.preprocessing import helpers as preprocessing_helpers

        orig = mock.Mock(return_value={"mdx_dim_f_set": 99})
        assert preprocessing_helpers._safe_load_model_data_using_hash(orig, "other-model")["mdx_dim_f_set"] == 99

        orig_fail = mock.Mock(side_effect=ValueError("offline"))
        defaulted = preprocessing_helpers._safe_load_model_data_using_hash(orig_fail, "UVR-MDX-NET-Inst_HQ_3")
        assert defaulted["mdx_n_fft_scale_set"] == 6144

        with pytest.raises(ValueError, match="offline"):
            preprocessing_helpers._safe_load_model_data_using_hash(orig_fail, "other-model.onnx")


class TestUnlistedLocalMdxModel:
    """VOCAL_SEPARATION_MODEL naming a local .onnx that audio-separator doesn't list."""

    @staticmethod
    def _patched(tmp_path, orig_download):
        fake_cls = type("FakeSeparator", (), {"is_patched": False, "download_model_files": orig_download})
        with mock.patch("importlib.import_module") as mock_import:
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()
        instance = fake_cls()
        instance.model_file_dir = str(tmp_path)
        return instance

    def test_unlisted_local_file_loads_as_mdx(self, tmp_path, caplog):
        """The library refuses the name; the file in the model folder is used, with a warning."""
        (tmp_path / "UVR-MDX-NET-Inst_HQ_3-int8.onnx").write_bytes(b"onnx")
        refuse = mock.MagicMock(side_effect=ValueError("Model file X not found in supported model files"))
        instance = self._patched(tmp_path, refuse)
        with caplog.at_level("WARNING"):
            got = instance.download_model_files("UVR-MDX-NET-Inst_HQ_3-int8.onnx")
        assert got == (
            "UVR-MDX-NET-Inst_HQ_3-int8.onnx",
            "MDX",
            "UVR-MDX-NET-Inst_HQ_3-int8",
            str(tmp_path / "UVR-MDX-NET-Inst_HQ_3-int8.onnx"),
            None,
        )
        assert "not in audio-separator's model list" in caplog.text

    def test_listed_models_still_download(self, tmp_path):
        """A name the library knows goes through its downloader even with a local file present."""
        (tmp_path / "Kim_Vocal_2.onnx").write_bytes(b"onnx")
        download = mock.MagicMock(return_value=("Kim_Vocal_2.onnx", "MDX", "Kim Vocal 2", "/dl/Kim_Vocal_2.onnx", None))
        assert self._patched(tmp_path, download).download_model_files("Kim_Vocal_2.onnx")[3] == "/dl/Kim_Vocal_2.onnx"

    def test_unlisted_name_without_a_local_file_keeps_the_library_error(self, tmp_path):
        """No file, or not an .onnx: the library's own error stands."""
        (tmp_path / "custom.ckpt").write_bytes(b"x")
        refuse = mock.MagicMock(side_effect=ValueError("not found in supported model files"))
        instance = self._patched(tmp_path, refuse)
        for name in ("missing.onnx", "custom.ckpt"):
            with pytest.raises(ValueError, match="supported model files"):
                instance.download_model_files(name)

    def test_no_library_downloader_still_finds_the_local_file(self, tmp_path):
        """Without the library's downloader, a local unlisted .onnx is still loaded."""
        (tmp_path / "UVR-MDX-NET-Inst_HQ_3-int8.onnx").write_bytes(b"onnx")
        assert self._patched(tmp_path, None).download_model_files("UVR-MDX-NET-Inst_HQ_3-int8.onnx")[1] == "MDX"

    def test_hq3_variant_gets_hq3_parameters(self):
        """An unknown hash for an HQ_3-named file falls back to HQ_3's model data."""
        orig_fail = mock.Mock(side_effect=ValueError("Unsupported Model File"))
        data = preprocessing_helpers._safe_load_model_data_using_hash(orig_fail, "/models/UVR-MDX-NET-Inst_HQ_3-int8.onnx")
        assert data["mdx_dim_f_set"] == 3072

    def test_other_library_errors_are_not_masked(self, tmp_path):
        """Only the unsupported-name error falls back; any other ValueError stands."""
        (tmp_path / "UVR-MDX-NET-Inst_HQ_3-int8.onnx").write_bytes(b"onnx")
        broken = mock.MagicMock(side_effect=ValueError("could not parse model list"))
        with pytest.raises(ValueError, match="could not parse"):
            self._patched(tmp_path, broken).download_model_files("UVR-MDX-NET-Inst_HQ_3-int8.onnx")

    def test_names_with_a_directory_part_are_refused(self, tmp_path):
        """A path in the name can't reach a .onnx outside the model folder."""
        models = tmp_path / "models"
        models.mkdir()
        (tmp_path / "outside.onnx").write_bytes(b"onnx")
        (models / "sub").mkdir()
        (models / "sub" / "nested.onnx").write_bytes(b"onnx")
        refuse = mock.MagicMock(side_effect=ValueError("Model file X not found in supported model files"))
        instance = self._patched(models, refuse)
        for name in ("../outside.onnx", str(tmp_path / "outside.onnx"), "sub/nested.onnx"):
            with pytest.raises(ValueError, match="supported model files"):
                instance.download_model_files(name)
