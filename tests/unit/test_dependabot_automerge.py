"""Which Dependabot pull requests the auto-merge workflow merges, labels or leaves for a person.

The step's script is read from .github/workflows/dependabot-automerge.yml and run by bash with
the environment fetch-metadata would give it, and a stand-in gh that records what it is asked.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "dependabot-automerge.yml"
PATCH, MINOR, MAJOR = (f"version-update:semver-{kind}" for kind in ("patch", "minor", "major"))
NV, IN = "needs-nvidia-gpu-check", "needs-intel-gpu-check"


def _script() -> str:
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["automerge"]["steps"]
    return next(step["run"] for step in steps if step.get("name", "").startswith("Auto-merge"))


def _decide(tmp_path, inputs):
    """Run the step with (ecosystem, update, names, group, directory) and say what it did: merge,
    the hold labels it added (sorted, joined by +), or hold."""
    ecosystem, update, names, group, directory = inputs
    calls = tmp_path / "gh-calls"
    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\necho "$*" >>"{calls}"\n', encoding="utf-8")
    gh.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PR": "7",
        "ECOSYSTEM": ecosystem,
        "UPDATE": update,
        "NAMES": names,
        "GROUP": group,
        "DIRECTORY": directory,
    }
    subprocess.run(["bash", "-e", "-c", _script()], env=env, check=True, capture_output=True, text=True)
    recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""
    if "pr merge" in recorded:
        return "merge"
    labels = sorted(line.rsplit(" ", 1)[-1] for line in recorded.splitlines() if "--add-label" in line)
    return "+".join(labels) or "hold"


@pytest.mark.parametrize(
    "case",
    [
        ("pip", PATCH, "certifi", "", "/", "merge"),
        ("pip", MINOR, "requests", "", "/", "hold"),
        ("pip", MINOR, "requests, certifi, idna", "python", "/", "hold"),  # a pip group with one minor bump
        ("pip", PATCH, "requests, certifi", "python", "/", "merge"),
        ("github_actions", MINOR, "actions/checkout, actions/setup-python", "actions", "/", "merge"),
        ("npm_and_yarn", MINOR, "eslint, vitest", "npm", "/", "merge"),
        ("npm_and_yarn", MAJOR, "eslint", "", "/", "hold"),
        ("docker", PATCH, "python", "docker", "/", "hold"),  # a docker base, even at patch
        ("docker", PATCH, "ubuntu", "", "/docker", "hold"),
        # The hardware check each GPU or ML update waits for, by name.
        ("pip", PATCH, "certifi, torch", "python", "/", NV),  # one CUDA-stack name in a group, at patch
        ("pip", PATCH, "nvidia-cuda-nvrtc", "", "/", NV),
        ("pip", PATCH, "triton", "", "/", NV),
        ("pip", PATCH, "openvino", "", "/", IN),
        ("pip", PATCH, "certifi , openvino-genai ", "python", "/", IN),  # names with spaces around them
        ("pip", PATCH, "level-zero", "", "/", IN),
        ("pip", PATCH, "numpy, onnxruntime-gpu", "python", "/", f"{IN}+{NV}"),  # onnxruntime: both stacks
        ("pip", PATCH, "tokenizers", "", "/", f"{IN}+{NV}"),
        ("pip", PATCH, "torch, openvino", "", "/", f"{IN}+{NV}"),
        # The WhisperX lock is only in the NVIDIA images.
        ("pip", PATCH, "huggingface-hub", "gpu-ml", "/docker/requirements", NV),
        ("pip", MAJOR, "python-dateutil", "", "/docker/requirements", NV),
        ("pip", MINOR, "requests", "python", "/docker/requirements/", NV),
        ("pip", PATCH, "certifi", "", "/docker/requirements", "merge"),
    ],
)
def test_the_decision_table(tmp_path, case):
    """Patch for pip, patch or minor for npm and Actions; GPU/ML and docker bases always wait,
    labelled with the hardware check they wait for.

    Each case is (ecosystem, update type, dependency names, group, directory, expected decision).
    """
    *inputs, expected = case
    assert _decide(tmp_path, tuple(inputs)) == expected
