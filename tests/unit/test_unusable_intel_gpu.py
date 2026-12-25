"""An Intel GPU or NPU whose device node exists while OpenVINO can't use it must not be claimed."""

import importlib
import logging
import os
import sys
from unittest import mock

import pytest

import modules.core.config as config_module
from modules.monitoring import execution_status

pytestmark = pytest.mark.usefixtures("restore_config_after_reload")

_NODES = ("/dev/dri", "/dev/accel/accel0")


def _load(openvino_devices: list[str] | None, *, cuda: int = 0, nodes: tuple = ("/dev/dri",), **env: str):
    """Reload config on a made-up host with an Intel render node (or these ``nodes``) and these OpenVINO devices (None: no OpenVINO)."""
    exists = os.path.exists
    settings = {"ASR_ENGINE": "INTEL-WHISPER", "ASR_DEVICE": "AUTO", "ASR_PREPROCESS_DEVICE": "AUTO", **env}
    core = mock.MagicMock(available_devices=openvino_devices)
    openvino = None if openvino_devices is None else mock.MagicMock(Core=mock.Mock(return_value=core))
    core.get_property.side_effect = lambda _dev, key: "GPU: vendor=0x8086" if key == "DEVICE_ARCHITECTURE" else "Intel Arc"
    with (
        mock.patch.dict(os.environ, settings),
        mock.patch("ctranslate2.get_cuda_device_count", return_value=cuda),
        mock.patch.dict(sys.modules, {"openvino": openvino}),
        mock.patch("modules.core.config_helpers._has_amd_hardware", return_value=False),
        mock.patch("modules.core.config_helpers._is_intel_drm_present", return_value=True),
        mock.patch("os.path.exists", side_effect=lambda path: path in nodes if path in _NODES else exists(path)),
    ):
        importlib.reload(config_module)
    return config_module


def _unit_types(config) -> list[str]:
    return [unit["type"] for unit in config.HARDWARE_UNITS]


@pytest.mark.parametrize("engine", ["INTEL-WHISPER", "PARAKEET", "FASTER-WHISPER"])
@pytest.mark.parametrize("device", ["AUTO", "GPU"])
def test_everything_runs_on_the_cpu_when_openvino_lists_no_gpu(engine, device, caplog):
    """Every engine, vocal isolation and /status name the CPU, also when the settings ask for the GPU."""
    with caplog.at_level(logging.WARNING):
        config = _load(["CPU"], ASR_ENGINE=engine, ASR_DEVICE=device, ASR_PREPROCESS_DEVICE=device)
    assert (_unit_types(config), config.DEVICE, config.PREPROCESS_DEVICE) == (["CPU"], "CPU", "CPU")
    assert config.ASR_ENGINE == ("FASTER-WHISPER" if engine == "INTEL-WHISPER" else engine)
    unit = config.HARDWARE_UNITS[0]
    assert execution_status.asr_execution(unit)["device"] == execution_status.uvr_execution(unit)["device"] == "CPU"
    assert caplog.text.count("OpenVINO can't use it") == 1


def test_a_gpu_openvino_lists_is_used_as_before(caplog):
    """A working card keeps its unit, engine and compute type, and nothing is warned about."""
    with caplog.at_level(logging.WARNING):
        config = _load(["CPU", "GPU"])
    assert config.HARDWARE_UNITS == [{"type": "GPU", "id": "GPU", "name": "Intel Arc"}]
    assert (config.ASR_ENGINE, config.DEVICE, config.PREPROCESS_DEVICE) == ("INTEL-WHISPER", "GPU", "GPU")
    assert "OpenVINO can't use it" not in caplog.text


@pytest.mark.parametrize("device", ["AUTO", "GPU"])
def test_an_nvidia_card_does_the_work_beside_an_unusable_intel_gpu(device):
    """On a hybrid host the NVIDIA card takes both stages, and no Intel unit takes tasks."""
    config = _load(["CPU"], cuda=1, ASR_ENGINE="AUTO", ASR_DEVICE=device, ASR_PREPROCESS_DEVICE=device)
    assert (_unit_types(config), config.DEVICE, config.PREPROCESS_DEVICE) == (["CUDA"], "CUDA", "CUDA")


def test_a_hybrid_host_keeps_both_working_gpus():
    """With both cards working, the pool still has both."""
    assert _unit_types(_load(["CPU", "GPU"], cuda=1, ASR_ENGINE="AUTO")) == ["CUDA", "GPU"]


@pytest.mark.parametrize("device", ["AUTO", "NPU"])
def test_an_npu_node_alone_puts_no_npu_in_the_pool(device, caplog):
    """OpenVINO answered without an NPU, so everything runs on the CPU and one warning says why."""
    with caplog.at_level(logging.WARNING):
        config = _load(["CPU"], nodes=("/dev/accel/accel0",), ASR_DEVICE=device, ASR_PREPROCESS_DEVICE=device)
    assert (_unit_types(config), config.DEVICE, config.PREPROCESS_DEVICE) == (["CPU"], "CPU", "CPU")
    assert config.ASR_ENGINE == "FASTER-WHISPER"
    assert caplog.text.count("OpenVINO lists no NPU") == 1


def test_a_working_gpu_takes_the_isolation_an_unusable_npu_was_asked_for():
    """The GPU keeps its unit, and a request for the NPU gets what AUTO would."""
    config = _load(["CPU", "GPU"], nodes=_NODES, ASR_PREPROCESS_DEVICE="NPU")
    assert (_unit_types(config), config.DEVICE, config.PREPROCESS_DEVICE) == (["GPU"], "GPU", "GPU")


def test_an_npu_openvino_lists_is_used_as_before(caplog):
    """A working NPU keeps its unit and takes the isolation, and nothing is warned about."""
    with caplog.at_level(logging.WARNING):
        config = _load(["CPU", "NPU"], nodes=("/dev/accel/accel0",))
    assert (_unit_types(config), config.PREPROCESS_DEVICE) == (["NPU"], "NPU")
    assert "OpenVINO lists no NPU" not in caplog.text


def test_an_npu_node_counts_for_nothing_in_an_image_without_openvino():
    """In the nvidia image the unit took vocal isolation from the card and ran it on the CPU."""
    config = _load(None, cuda=1, nodes=("/dev/accel/accel0",), ASR_ENGINE="AUTO")
    assert (_unit_types(config), config.DEVICE, config.PREPROCESS_DEVICE) == (["CUDA"], "CUDA", "CUDA")


@pytest.mark.parametrize(("nodes", "limit"), [((), "1"), (("/dev/accel/accel0",), "0")], ids=["no node", "no NPU wanted"])
def test_an_npu_named_in_the_settings_is_never_used_without_openvino(nodes, limit, caplog):
    """There's no device to warn about, and the card isolates."""
    with caplog.at_level(logging.WARNING):
        config = _load(None, cuda=1, nodes=nodes, ASR_ENGINE="FASTER-WHISPER", ASR_PREPROCESS_DEVICE="NPU", MAX_NPU_UNITS=limit)
    assert (_unit_types(config), config.PREPROCESS_DEVICE) == (["CUDA"], "CUDA")
    assert "OpenVINO lists no NPU" not in caplog.text


@pytest.mark.parametrize(("cuda", "expected"), [(1, "CUDA"), (0, "CPU")])
def test_isolation_asked_onto_an_npu_goes_elsewhere_in_an_image_without_openvino(cuda, expected, caplog):
    """Nothing there runs on an NPU. The device is named in one warning."""
    with caplog.at_level(logging.WARNING):
        config = _load(None, cuda=cuda, nodes=("/dev/accel/accel0",), ASR_ENGINE="FASTER-WHISPER", ASR_PREPROCESS_DEVICE="NPU")
    assert config.PREPROCESS_DEVICE == expected
    assert caplog.text.count("OpenVINO lists no NPU") == 1
