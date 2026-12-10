"""INTEL_REPETITION_PENALTY: the greedy loop guard's strength, settable for measurement."""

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
    ("raw", "expected"),
    [
        (None, 1.15),
        ("", 1.15),
        ("1.0", 1.0),
        ("1.05", 1.05),
        ("2.0", 2.0),
        ("2.01", 1.15),
        ("0.9", 1.15),
        ("3", 1.15),
        ("strong", 1.15),
        ("nan", 1.15),
    ],
)
def test_penalty_parses_and_refuses_meaningless_values(raw, expected):
    """1.0 turns the guard off; values below 1.0 or above 2.0 fall back to the default."""
    env = {key: value for key, value in os.environ.items() if key != "INTEL_REPETITION_PENALTY"}
    if raw is not None:
        env["INTEL_REPETITION_PENALTY"] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        reloaded = importlib.reload(config_intel)
    assert reloaded.INTEL_REPETITION_PENALTY == pytest.approx(expected)
