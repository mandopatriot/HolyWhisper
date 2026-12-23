"""The validation scripts refuse a device no image can use, before they touch a host."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _run(script: str, *args: str, **env: str) -> subprocess.CompletedProcess:
    command = ["bash", str(SCRIPTS / script), *args]
    return subprocess.run(command, capture_output=True, text=True, check=False, env={**os.environ, **env}, timeout=30)


@pytest.mark.parametrize("option", ["--device", "--preprocess"])
def test_remote_validate_refuses_amd(option):
    """The server ignores ASR_DEVICE=AMD, so the run would test the CPU under an AMD label."""
    result = _run("remote_validate.sh", "local", option, "AMD")
    assert (result.returncode, result.stderr) == (2, f"unknown {option} 'AMD' (AUTO|CPU|GPU|NPU|CUDA)\n")


@pytest.mark.parametrize("option", ["--device", "--preprocess"])
@pytest.mark.parametrize("device", ["AUTO", "CPU", "GPU", "NPU", "CUDA"])
def test_remote_validate_still_takes_the_other_devices(option, device):
    """The made-up suite after it is what stops the script here."""
    result = _run("remote_validate.sh", "local", option, device, "--suite", "none")
    assert result.returncode == 2 and "unknown --suite 'none'" in result.stderr


def test_a_matrix_row_for_amd_is_refused_with_the_plan(tmp_path):
    """Otherwise the row passes the plan check and fails once its machine's turn comes."""
    plan = tmp_path / "plan"
    plan.write_text("box|local|cpu|FASTER-WHISPER|CPU|smoke||AMD|off\n", encoding="utf-8")
    result = _run("validation_matrix.sh", "--dry-run", VALIDATION_MATRIX_PLAN=str(plan))
    assert result.returncode == 2 and "box: unknown device 'AMD'" in result.stderr
