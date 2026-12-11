"""INTEL_GPU_BEAM_SEARCH: the switch that lets an Intel GPU keep beam search."""

import importlib
import os
from unittest import mock

import pytest

from modules.core import config_intel


@pytest.fixture(autouse=True)
def _reload_after():
    yield
    importlib.reload(config_intel)


@pytest.mark.parametrize(
    ("device", "switch", "expected"),
    [
        ("CPU", False, True),
        ("cpu", False, True),
        ("GPU", False, False),
        ("GPU.1", True, True),
        ("NPU", True, False),
        ("", True, False),
        (None, True, False),
    ],
)
def test_beam_search_runs_on(device, switch, expected):
    """CPU always may; a GPU only with INTEL_GPU_BEAM_SEARCH; the NPU never."""
    with mock.patch.object(config_intel, "INTEL_GPU_BEAM_SEARCH", switch):
        assert config_intel.beam_search_runs_on(device) is expected


@pytest.mark.parametrize(("raw", "expected"), [(None, False), ("true", True), ("1", True), ("no", False)])
def test_gpu_beam_search_flag(raw, expected):
    """The switch is off unless set."""
    env = {key: value for key, value in os.environ.items() if key != "INTEL_GPU_BEAM_SEARCH"}
    if raw is not None:
        env["INTEL_GPU_BEAM_SEARCH"] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        reloaded = importlib.reload(config_intel)
    assert reloaded.INTEL_GPU_BEAM_SEARCH is expected
