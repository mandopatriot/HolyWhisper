"""Which ONNX Runtime a process loads when ASR_DEVICE isn't set, and what a worker does with its parent's path."""

import importlib
import multiprocessing
import os
import sys
from unittest import mock

import pytest

from modules.core import bootstrap


def _initialize(monkeypatch, *, nvidia=False, intel=False, env=None):
    """Run the bootstrap on a made-up host with every vendor build in the image; the directory it puts first on sys.path."""
    for name in ("ASR_DEVICE", "DEVICE", "ASR_PREPROCESS_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(bootstrap, "_ensure_wsl_library_path", lambda: None)
    monkeypatch.setattr(bootstrap, "_detect_intel_hardware", lambda _logger: intel)
    monkeypatch.setattr(bootstrap, "_detect_nvidia_hardware", lambda: nvidia)
    monkeypatch.setattr(bootstrap, "_detect_amd_hardware", lambda: False)
    monkeypatch.setattr(bootstrap, "_reimport_onnxruntime", lambda _logger, _library: None)
    monkeypatch.setattr(bootstrap.boot_diagnostics, "log_intel_runtime_diagnostics", lambda _logger: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    with mock.patch("modules.core.bootstrap.os.path.exists", side_effect=lambda path: str(path).startswith("/app/libs/")):
        bootstrap.initialize_hardware_path()
    return sys.path[0]


def test_an_unset_device_is_auto_on_an_nvidia_host(monkeypatch):
    """config reads an unset ASR_DEVICE as AUTO. The nvidia image doesn't set it, so the main process ran the CPU build."""
    assert _initialize(monkeypatch, nvidia=True) == "/app/libs/nvidia"
    assert _initialize(monkeypatch, nvidia=True, env={"ASR_DEVICE": ""}) == "/app/libs/nvidia"


def test_an_unset_device_is_auto_on_an_intel_host(monkeypatch):
    """The same on Intel, whose image does set ASR_DEVICE. Clearing it must not change the build."""
    assert _initialize(monkeypatch, intel=True) == "/app/libs/intel"


def test_an_unset_device_is_auto_with_both_cards(monkeypatch):
    """On nvidia-intel. Read as cpu, the unset device left the choice to the preprocess device, which took Intel's build."""
    assert _initialize(monkeypatch, nvidia=True, intel=True) == "/app/libs/nvidia"


def test_an_unset_device_stays_on_the_cpu_without_an_accelerator(monkeypatch):
    """AUTO finds nothing to use."""
    assert _initialize(monkeypatch) == "/app/libs/cpu"


def test_an_explicit_cpu_is_still_the_cpu(monkeypatch):
    """Only the unset case changes."""
    assert _initialize(monkeypatch, nvidia=True, env={"ASR_DEVICE": "CPU"}) == "/app/libs/cpu"


@pytest.mark.parametrize(
    "inherited",
    [
        pytest.param(["/app/libs/intel", "/app/libs/nvidia", "/app"], id="behind another build"),
        pytest.param(["/app/libs/nvidia", "/app"], id="already first"),
        pytest.param(["/app"], id="absent"),
    ],
)
def test_the_chosen_build_is_first_whatever_the_parent_left(monkeypatch, inherited):
    """A spawned worker inherits its parent's sys.path. Its own build has to come first, once."""
    monkeypatch.setattr(sys, "path", list(inherited))
    assert _initialize(monkeypatch, nvidia=True) == "/app/libs/nvidia"
    assert sys.path.count("/app/libs/nvidia") == 1
    assert sys.path[1:] == [entry for entry in inherited if entry != "/app/libs/nvidia"]


def _cuda_worker(libs: str, results) -> None:
    """What a CUDA vocal-isolation worker does first: its environment, then the bootstrap, then ONNX Runtime."""
    os.environ.update({"ASR_PREPROCESS_DEVICE": "CUDA", "WHISPER_WORKER_CONTEXT": "1"})
    for vendor in ("NVIDIA", "INTEL", "CPU"):
        setattr(bootstrap, f"_LIBS_{vendor}", os.path.join(libs, vendor.lower()))
    bootstrap.initialize_hardware_path()
    results.put(importlib.import_module("onnxruntime").__version__)


def test_a_cuda_worker_on_nvidia_intel_loads_the_nvidia_build(monkeypatch, tmp_path):
    """The real spawn, from a parent that has both builds on its path with Intel's first.

    That is a parent on NVIDIA that moved to Intel's build for a model it runs itself on the Intel GPU.
    """
    for vendor in ("nvidia", "intel", "cpu"):
        package = tmp_path / vendor / "onnxruntime"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f'__version__ = "{vendor}"\n', encoding="utf-8")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "intel"), str(tmp_path / "nvidia"), *sys.path])
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    worker = context.Process(target=_cuda_worker, args=(str(tmp_path), results))
    worker.start()
    try:
        assert results.get(timeout=60) == "nvidia"
    finally:
        worker.join(timeout=10)
