"""Settings for AMD cards from an older compose file: the server starts without them and names them in one line."""

import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from modules.core import amd_settings, bootstrap

_ROOT = Path(__file__).resolve().parents[2]
_NAMES = ("MAX_AMD_UNITS", "ROCM_PATH", "HIP_VISIBLE_DEVICES", "ASR_DEVICE", "DEVICE", "ASR_PREPROCESS_DEVICE")
_LINE = "AMD cards aren't used since 2.2"

#: The real start on a host with an AMD card's device node, up to the pages, and a worker process spawned from it.
_SERVER = """
import importlib, json, multiprocessing, os
exists = os.path.exists
os.path.exists = lambda path: path == "/dev/kfd" or exists(path)
import tests.mock_setup
import holywhisper
from fastapi.testclient import TestClient
client = TestClient(holywhisper.create_app(testing=True))
pages = {path: client.get(path, headers={"Accept": "text/html"}) for path in ("/status", "/metrics", "/dashboard")}
worker = multiprocessing.get_context("spawn").Process(target=importlib.import_module, args=("modules.core.config",))
worker.start()
worker.join(60)
from modules.core import config
found = {"units": config.HARDWARE_UNITS, "devices": [config.DEVICE, config.PREPROCESS_DEVICE], "worker": worker.exitcode}
print("\\n" + json.dumps(found | {"pages": {path: [page.status_code, page.text] for path, page in pages.items()}}))
"""


@pytest.fixture(name="env")
def _env(monkeypatch):
    """No device setting and no AMD one, whatever the machine has. ``drop`` changes the environment, so it's put back."""
    for name in _NAMES:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return monkeypatch


def _lines(caplog) -> list[str]:
    logger = logging.getLogger("test_amd_settings")
    with caplog.at_level(logging.INFO, logger=logger.name):
        amd_settings.drop(logger)
    return [record.getMessage() for record in caplog.records]


def test_all_of_them_are_named_in_one_line_once(env, caplog):
    """The second call is a worker's: it starts from the same environment."""
    env.setenv("MAX_AMD_UNITS", "two")
    env.setenv("ROCM_PATH", "/opt/rocm")
    env.setenv("ASR_DEVICE", "amd:0")
    assert _lines(caplog) == [f"{_LINE}, so these settings do nothing: MAX_AMD_UNITS=two, ROCM_PATH=/opt/rocm, ASR_DEVICE=amd:0"]
    assert not set(_NAMES) & set(os.environ)
    assert len(_lines(caplog)) == 1


@pytest.mark.parametrize("device", ["AMD", " rocm ", "dml", "DirectML"])
@pytest.mark.parametrize("name", ["ASR_DEVICE", "DEVICE", "ASR_PREPROCESS_DEVICE"])
def test_a_device_setting_that_names_an_amd_card_is_auto_again(env, caplog, name, device):
    """Each spelling the server took before 2.2."""
    env.setenv(name, device)
    assert len(_lines(caplog)) == 1 and name not in os.environ


def test_other_settings_stay_and_add_no_line(env, caplog):
    """Compose hands over empty values, and an NVIDIA or Intel host's devices are none of this."""
    kept = {"MAX_AMD_UNITS": "", "HIP_VISIBLE_DEVICES": "", "ASR_DEVICE": "CUDA", "ASR_PREPROCESS_DEVICE": "GPU"}
    for name, value in kept.items():
        env.setenv(name, value)
    assert not _lines(caplog)
    assert {name: os.environ.get(name) for name in kept} == kept


def test_an_nvidia_host_set_to_amd_loads_the_nvidia_build(env):
    """ASR_DEVICE=AMD took the CPU's ONNX Runtime there, though the server decoded on the NVIDIA card."""
    chosen = []
    env.setenv("ASR_DEVICE", "AMD")
    env.setattr(bootstrap, "_detect_intel_hardware", lambda _logger: False)
    env.setattr(bootstrap, "_detect_nvidia_hardware", lambda: True)
    env.setattr(bootstrap, "_activate_target_library", lambda _logger, library, _reason: chosen.append(library))
    env.setattr(bootstrap.os.path, "exists", lambda path: path in ("/app/libs/nvidia", "/app/libs/cpu"))
    bootstrap.initialize_hardware_path()
    assert chosen == ["/app/libs/nvidia"]


def test_the_server_starts_with_all_of_them_on_a_host_with_an_amd_card(env, tmp_path):
    """One line in the log, workers included, one CPU unit, and no AMD on /status, /metrics or the dashboard."""
    for name in ("WHISPER_PERSISTENT_DIR", "WHISPER_STATE_DIR", "WHISPER_LOG_DIR", "WHISPER_TEMP_DIR", "OV_CACHE_DIR"):
        env.setenv(name, str(tmp_path / name))
    for name in ("API_KEY", "WHISPER_API_KEY", "WHISPER_WORKER_CONTEXT"):
        env.delenv(name, raising=False)
    old = {"MAX_AMD_UNITS": "1", "ROCM_PATH": "/opt/rocm", "HIP_VISIBLE_DEVICES": "0", "ASR_DEVICE": "AMD", "ASR_PREPROCESS_DEVICE": "AMD"}
    for name, value in (old | {"METRICS_ENABLED": "true"}).items():
        env.setenv(name, value)
    ran = subprocess.run([sys.executable, "-c", _SERVER], cwd=_ROOT, capture_output=True, text=True, check=False, timeout=120)
    assert ran.returncode == 0, ran.stderr
    log, found = ran.stdout.rstrip().rsplit("\n", 1)
    found = json.loads(found)
    assert found["units"] == [{"type": "CPU", "id": "CPU", "name": "Host CPU"}]
    assert found["devices"] == ["CPU", "CPU"] and found["worker"] == 0
    for path, (status, text) in found["pages"].items():
        assert status == 200, path
        assert not re.search(r"\bamd|rocm|radeon", text, flags=re.IGNORECASE), path
    named = [line for line in (log + ran.stderr).splitlines() if re.search(r"\bamd|rocm|hip_visible", line, flags=re.IGNORECASE)]
    assert len(named) == 1 and all(f"{name}={value}" in named[0] for name, value in old.items()), named
