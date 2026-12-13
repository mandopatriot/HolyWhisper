"""own_gpu_memory_mb: the GPU memory this process's DRM clients hold, from fdinfo."""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.inference.engines import gpu_memory


def _fdinfo(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")


def test_an_i915_client_sums_its_regions(tmp_path):
    text = "pos: 0\ndrm-driver: i915\ndrm-client-id: 12\n"
    text += "drm-total-local0: 3145728 KiB\ndrm-total-system0: 1024 KiB\ndrm-resident-local0: 3000000 KiB\n"
    _fdinfo(tmp_path, "7", text)
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) == 3073.0


def test_a_client_seen_through_two_descriptors_counts_once(tmp_path):
    text = "drm-driver: xe\ndrm-client-id: 4\ndrm-total-vram0: 2048 MiB\ndrm-total-gtt: 512 MiB\n"
    _fdinfo(tmp_path, "5", text)
    _fdinfo(tmp_path, "6", text)
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) == 2560.0


def test_two_clients_add_up(tmp_path):
    _fdinfo(tmp_path, "5", "drm-driver: i915\ndrm-client-id: 1\ndrm-total-local0: 1 GiB\n")
    _fdinfo(tmp_path, "6", "drm-driver: i915\ndrm-client-id: 2\ndrm-total-local0: 1048576 KiB\n")
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) == 2048.0


def test_no_drm_client_reads_as_unknown(tmp_path):
    _fdinfo(tmp_path, "0", "pos: 0\nflags: 02\n")
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) is None


def test_a_missing_directory_reads_as_unknown(tmp_path):
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path / "absent")) is None


def test_unparsable_amounts_count_as_nothing(tmp_path):
    _fdinfo(tmp_path, "5", "drm-driver: i915\ndrm-client-id: 1\ndrm-total-local0: lots\ndrm-total-system0: 1048576 KiB\n")
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) == 1024.0


class TestTheCardsOwnMemory:
    """device_total_mb: GPU_DEVICE_TOTAL_MEM_SIZE for a GPU, None for anything else or on failure."""

    @pytest.fixture(autouse=True)
    def _fresh_cache(self):
        gpu_memory.device_total_mb.cache_clear()
        gpu_memory.device_is_integrated.cache_clear()
        yield
        gpu_memory.device_total_mb.cache_clear()
        gpu_memory.device_is_integrated.cache_clear()

    @staticmethod
    def _openvino(core):
        return mock.patch.object(gpu_memory.importlib, "import_module", return_value=SimpleNamespace(Core=lambda: core))

    def test_a_gpu_reports_its_memory_in_mib(self):
        core = mock.MagicMock()
        core.get_property.return_value = 6064541696
        with self._openvino(core):
            assert gpu_memory.device_total_mb("GPU.0") == 5783.6
        core.get_property.assert_called_once_with("GPU.0", "GPU_DEVICE_TOTAL_MEM_SIZE")

    def test_it_is_read_once_per_device(self):
        core = mock.MagicMock()
        core.get_property.return_value = 6064541696
        with self._openvino(core):
            gpu_memory.device_total_mb("GPU")
            gpu_memory.device_total_mb("GPU")
        assert core.get_property.call_count == 1

    @pytest.mark.parametrize("device", [None, "", "CPU", "NPU"])
    def test_anything_but_a_gpu_is_unknown(self, device):
        with mock.patch.object(gpu_memory.importlib, "import_module") as imported:
            assert gpu_memory.device_total_mb(device) is None
        imported.assert_not_called()

    def test_a_property_that_cannot_be_read_is_unknown(self):
        core = mock.MagicMock()
        core.get_property.side_effect = RuntimeError("not supported")
        with self._openvino(core):
            assert gpu_memory.device_total_mb("GPU") is None

    @pytest.mark.parametrize(("kind", "expected"), [("Type.INTEGRATED", True), ("Type.DISCRETE", False), ("integrated", True)])
    def test_the_device_type_says_whether_it_is_integrated(self, kind, expected):
        core = mock.MagicMock()
        core.get_property.return_value = kind
        with self._openvino(core):
            assert gpu_memory.device_is_integrated("GPU") is expected
        core.get_property.assert_called_once_with("GPU", "DEVICE_TYPE")

    @pytest.mark.parametrize("device", [None, "CPU", "NPU"])
    def test_anything_but_a_gpu_is_not_integrated(self, device):
        assert gpu_memory.device_is_integrated(device) is False

    def test_a_device_type_that_cannot_be_read_is_not_integrated(self):
        core = mock.MagicMock()
        core.get_property.side_effect = RuntimeError("not supported")
        with self._openvino(core):
            assert gpu_memory.device_is_integrated("GPU") is False
