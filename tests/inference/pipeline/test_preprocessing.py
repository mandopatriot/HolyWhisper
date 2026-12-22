"""Core preprocessing manager/cache tests (split suite entry)."""

import os
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.inference.pipeline import openvino_resolver, preprocessing
from modules.inference.pipeline.preprocessing import PreprocessingManager


@pytest.fixture
def prep_manager():
    """Fixture to provide a clean PreprocessingManager instance."""
    unit = {"id": "CPU", "type": "CPU", "name": "CPU"}
    return PreprocessingManager(assigned_unit=unit)


@pytest.fixture(autouse=True)
def reset_openvino_family_circuit_breaker():
    openvino_resolver.clear_openvino_disabled_families()
    yield
    openvino_resolver.clear_openvino_disabled_families()


class TestManagerBasics:
    """Tests for basic manager operations."""

    def test_init_defaults(self):
        with mock.patch("modules.inference.pipeline.preprocessing.config") as mock_cfg:
            mock_cfg.PREPROCESS_DEVICE = "AUTO"
            pm = PreprocessingManager()
            assert pm._device_id == "AUTO"

    def test_unload_model(self, prep_manager):
        prep_manager.separator = mock.MagicMock()
        prep_manager.unload_model()
        assert prep_manager.separator is None

    def test_offload(self, prep_manager):
        prep_manager.separator = mock.MagicMock()
        with mock.patch("modules.inference.pipeline.preprocessing.utils.clear_gpu_cache") as mock_clear:
            prep_manager.offload()
            assert prep_manager.separator is None
            mock_clear.assert_called_once()
        prep_manager.offload()


def test_lazy_import_returns_audio_separators_class(monkeypatch):
    """The first call imports audio_separator.separator and keeps its Separator class."""
    stub = SimpleNamespace(Separator=type("Separator", (), {}))
    monkeypatch.setattr(preprocessing, "Separator", None)
    with mock.patch.object(preprocessing.importlib, "import_module", return_value=stub) as imported:
        assert preprocessing._lazy_import_separator() is stub.Separator
        assert preprocessing._lazy_import_separator() is stub.Separator
    imported.assert_called_once_with("audio_separator.separator")


def test_lazy_import_without_audio_separator_returns_none(monkeypatch):
    """A missing audio-separator gives None, not an exception."""
    monkeypatch.setattr(preprocessing, "Separator", None)
    with mock.patch.object(preprocessing.importlib, "import_module", side_effect=ImportError("absent")):
        assert preprocessing._lazy_import_separator() is None


class TestCandidateOutputDirs:
    """Tests for _candidate_output_dirs()."""

    def test_returns_list_no_duplicates(self):
        dirs = preprocessing._candidate_output_dirs()
        assert isinstance(dirs, list)
        assert len(dirs) == len(set(dirs))

    def test_cache_dir_is_first(self):
        dirs = preprocessing._candidate_output_dirs()
        assert dirs[0] == str(preprocessing.CACHE_DIR)

    def test_persistent_temp_dir_included(self):
        with mock.patch("os.path.isdir", return_value=True):
            dirs = preprocessing._candidate_output_dirs()
            assert os.path.abspath(preprocessing.config.PERSISTENT_TEMP_DIR) in dirs

    def test_candidate_dirs_no_shm_dependency(self):
        with mock.patch("os.path.isdir", return_value=False):
            dirs = preprocessing._candidate_output_dirs()
            assert "/dev/shm" not in dirs
