"""unit_rest: when a job whose unit didn't load goes on to another unit, and when it ends."""

import pytest

from modules.core import config
from modules.inference import scheduler
from modules.inference.runtime import unit_rest

UNITS = [{"type": "CUDA", "id": "cuda:0"}, {"type": "GPU", "id": "GPU"}, {"type": "GPU", "id": "GPU.1"}]


@pytest.fixture(name="state")
def _state(monkeypatch):
    """Three units, one job on each."""
    monkeypatch.setattr(config, "HARDWARE_UNITS", UNITS)
    state = scheduler.SchedulerState()
    yield state
    unit_rest.end_all(state)


@pytest.mark.parametrize("resting", [[], [UNITS[1]]], ids=["none-rests", "one-rests"])
def test_a_job_that_tried_every_unit_ends_whatever_rests(state, resting):
    """While other jobs were trying a unit it didn't rest, and a job went round again: up to 17 loads before its client got the error."""
    for unit in resting:
        assert unit_rest.begin(state, unit, {unit["id"]})
    assert not unit_rest.begin(state, UNITS[0], {unit["id"] for unit in UNITS})
    assert UNITS[0]["id"] not in state.resting_units


def test_a_job_with_a_unit_left_to_try_goes_on(state):
    """Its unit rests, and the third one is still to be tried."""
    assert unit_rest.begin(state, UNITS[0], {"cuda:0", "GPU"})
    assert list(state.resting_units) == ["cuda:0"]
