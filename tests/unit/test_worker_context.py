"""An isolated worker must not re-probe accelerator hardware.

The parent already decided which unit the worker serves, so probing again is redundant --
and not free: ctranslate2.get_cuda_device_count() maps the NVIDIA driver libraries into
the process even when CUDA_VISIBLE_DEVICES hides every device, so an Intel-only UVR
worker still appeared in nvidia-smi. Skipping the probe keeps a worker's address space
confined to the vendor it serves.
"""

import os
from unittest import mock

import pytest

from modules.core import config_helpers, config_resolution, engine_registry


def test_worker_context_is_detected_from_the_environment():
    """A worker interpreter is identified by the variable its parent sets, nothing else."""
    with mock.patch.dict(os.environ, {"WHISPER_WORKER_CONTEXT": "1"}):
        assert config_helpers.is_worker_context() is True

    for unset in ({}, {"WHISPER_WORKER_CONTEXT": "0"}, {"WHISPER_WORKER_CONTEXT": "off"}):
        with mock.patch.dict(os.environ, unset, clear=True):
            assert config_helpers.is_worker_context() is False


def test_worker_context_skips_every_vendor_probe():
    """No CUDA, AMD or OpenVINO enumeration may happen inside a worker."""
    units: list[dict] = []
    with mock.patch.dict(os.environ, {"WHISPER_WORKER_CONTEXT": "1"}):
        with (
            mock.patch.object(config_helpers, "_detect_cuda_hardware") as cuda,
            mock.patch.object(config_helpers, "_detect_amd_hardware") as amd,
            mock.patch.object(config_helpers, "_detect_intel_hardware") as intel,
        ):
            device, prep, compute = config_helpers.detect_hardware(1, 1, 1, 1, units)

    cuda.assert_not_called()
    amd.assert_not_called()
    intel.assert_not_called()
    assert (device, prep, compute) == ("CPU", "CPU", "int8")


@pytest.mark.parametrize(
    ("asr_device", "unit"),
    [
        ("GPU", {"type": "GPU", "id": "GPU", "name": "Intel GPU"}),
        ("npu", {"type": "NPU", "id": "NPU", "name": "Intel NPU"}),
        ("CPU", {"type": "CPU", "id": "CPU", "name": "Host CPU"}),
        ("CUDA", {"type": "CPU", "id": "CPU", "name": "Host CPU"}),
        ("", {"type": "CPU", "id": "CPU", "name": "Host CPU"}),
    ],
)
def test_worker_context_still_yields_a_usable_unit_list(asr_device, unit):
    """config asserts a non-empty pool. The stand-in is the Intel unit the parent dispatched to
    (isolated_engine sets ASR_DEVICE), and a CPU placeholder otherwise, as before."""
    units: list[dict] = []
    with mock.patch.dict(os.environ, {"WHISPER_WORKER_CONTEXT": "1", "ASR_DEVICE": asr_device}):
        config_helpers.detect_hardware(1, 1, 1, 1, units)

    assert units == [unit]


@pytest.mark.parametrize(
    ("engine", "device"),
    [
        (engine_registry.ENGINE_INTEL_WHISPER, "GPU"),
        (engine_registry.ENGINE_INTEL_WHISPER, "NPU"),
        (engine_registry.ENGINE_FASTER_WHISPER, "CPU"),
    ],
)
def test_a_workers_resolution_keeps_its_parents_engine_quietly(engine, device):
    """A worker resolving its own config keeps the engine and unit its parent handed it and logs
    no fallback. Before, an INTEL-WHISPER worker on the A380 logged "no Intel GPU/NPU available",
    "no unit of that type is in the pool" and "FASTER-WHISPER cannot drive GPU" on every start."""
    units: list[dict] = []
    with mock.patch.dict(os.environ, {"WHISPER_WORKER_CONTEXT": "1", "ASR_DEVICE": device}):
        config_helpers.detect_hardware(1, 1, 1, 1, units)
    log = mock.MagicMock()
    with mock.patch.object(engine_registry, "engine_is_installed", return_value=True):
        resolved = config_resolution.resolve_engine_and_pool(
            asr_engine_env=engine,
            asr_device_env=device,
            device=device,
            hardware_units=units,
            isolate_engines=True,
            hybrid_env="",
            logger=log,
        )
    assert (resolved["ASR_ENGINE"], resolved["DEVICE"]) == (engine, device)
    assert units == [{"type": device, "id": device, "name": {"GPU": "Intel GPU", "NPU": "Intel NPU", "CPU": "Host CPU"}[device]}]
    log.warning.assert_not_called()
    log.error.assert_not_called()


def test_the_api_process_still_probes():
    """The short-circuit must apply only to workers, never to the parent."""
    units: list[dict] = []
    with mock.patch.dict(os.environ, {}, clear=True):
        with (
            mock.patch.object(config_helpers, "_detect_cuda_hardware") as cuda,
            mock.patch.object(config_helpers, "_detect_amd_hardware"),
            # No create=True: this test exists to prove the probe is reached, so the
            # symbol must actually exist. create=True would invent it after a rename and
            # keep passing against a function nobody calls.
            mock.patch.object(config_helpers, "_detect_intel_hardware"),
        ):
            config_helpers.detect_hardware(1, 1, 1, 1, units)

    cuda.assert_called_once()
