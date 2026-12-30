"""Tests for the CUDA device ids provider dispatch accepts, and for an AMD card staying out of the pool."""

from unittest import mock

from modules.core import config_helpers as ch
from modules.inference.pipeline import openvino_provider_dispatch as pd

# ─────────────────────────────────────────────────────────────────────────────
# openvino_provider_dispatch: cuda_provider_config – multi-NVIDIA device IDs
# ─────────────────────────────────────────────────────────────────────────────


class TestCudaProviderConfigDeviceId:
    """cuda_provider_config must correctly extract device index from all ID formats."""

    def test_raw_zero(self):
        """Raw string index 0 converts to integer 0."""
        providers, opts = pd.cuda_provider_config("0")
        assert "CUDAExecutionProvider" in providers
        assert opts[0]["device_id"] == 0

    def test_cuda_colon_index(self):
        """cuda:N unit IDs extract device integer N."""
        _p, opts = pd.cuda_provider_config("cuda:1")
        assert opts[0]["device_id"] == 1

    def test_nvidia_colon_index(self):
        """'nvidia:N' unit IDs (used by scheduler) must resolve to the correct GPU."""
        _p, opts = pd.cuda_provider_config("nvidia:0")
        assert opts[0]["device_id"] == 0

    def test_nvidia_colon_second_gpu(self):
        """'nvidia:1' resolves to device index 1."""
        _p, opts = pd.cuda_provider_config("nvidia:1")
        assert opts[0]["device_id"] == 1

    def test_cuda_literal_string(self):
        """Literal string 'cuda' defaults to string index 0."""
        _p, opts = pd.cuda_provider_config("cuda")
        assert opts[0]["device_id"] == "0"

    def test_non_parseable_falls_back_to_zero(self):
        """Non-parseable string falls back to default string index 0."""
        _p, opts = pd.cuda_provider_config("bogus")
        assert opts[0]["device_id"] == "0"


class TestAmdCardIsIgnored:
    """No image can drive an AMD card, so it never becomes a unit, whatever the host exposes."""

    def test_an_amd_card_leaves_the_cpu_pool(self, monkeypatch):
        """/dev/kfd and ROCM_PATH used to add an AMD unit whose work ran on the CPU."""
        monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
        monkeypatch.setenv("ASR_DEVICE", "AMD")
        monkeypatch.delenv("WHISPER_WORKER_CONTEXT", raising=False)
        units: list[dict[str, str]] = []
        with (
            mock.patch.object(ch.os.path, "exists", side_effect=lambda path: path == "/dev/kfd"),
            mock.patch.object(ch.importlib, "import_module", side_effect=ImportError),
        ):
            assert ch.detect_hardware(1, 1, 1, units) == ("CPU", "CPU", "int8")
        assert units == [{"type": "CPU", "id": "CPU", "name": "Host CPU"}]
