"""INTEL_VAD_MODE (compact by default) and INTEL_VAD_THRESHOLD (0.3, or a deployment's VAD_THRESHOLD)."""

import importlib
import os
from unittest import mock

import pytest

from modules.core import config_intel

_NAMES = ("INTEL_VAD_MODE", "INTEL_VAD_THRESHOLD", "VAD_THRESHOLD")


@pytest.fixture(autouse=True)
def _reload_after():
    yield
    importlib.reload(config_intel)


def _reload(**env_values):
    env = {key: value for key, value in os.environ.items() if key not in _NAMES}
    env.update(env_values)
    with mock.patch.dict(os.environ, env, clear=True):
        return importlib.reload(config_intel)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, "compact"), ("", "compact"), ("compact", "compact"), ("mask", "mask"), (" MASK ", "mask"), ("other", "compact")],
)
def test_compact_is_the_default_and_only_mask_turns_it_off(raw, expected):
    """Unset, empty or any other value is compact; only "mask" (any case) keeps the old mode."""
    assert _reload(**({} if raw is None else {"INTEL_VAD_MODE": raw})).INTEL_VAD_MODE == expected


@pytest.mark.parametrize(
    ("env_values", "expected"),
    [
        ({}, 0.3),
        ({"INTEL_VAD_THRESHOLD": "0.25"}, 0.25),
        ({"VAD_THRESHOLD": "0.5"}, 0.5),
        ({"VAD_THRESHOLD": "0.5", "INTEL_VAD_THRESHOLD": "0.35"}, 0.35),
        ({"INTEL_VAD_THRESHOLD": "50"}, 0.3),
        ({"VAD_THRESHOLD": ""}, 0.3),
    ],
    ids=["default", "own-setting", "vad-threshold-kept", "own-setting-wins", "out-of-range", "empty"],
)
def test_the_intel_threshold_defaults_to_0_3_and_keeps_a_configured_vad_threshold(env_values, expected):
    """A deployment that set VAD_THRESHOLD keeps it on INTEL-WHISPER unless it sets INTEL_VAD_THRESHOLD."""
    assert _reload(**env_values).INTEL_VAD_THRESHOLD == pytest.approx(expected)
