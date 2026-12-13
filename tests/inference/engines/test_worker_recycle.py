"""RecyclePolicy: recycle the INTEL worker past a GPU-memory limit, or every N word requests."""

import logging

import pytest

from modules.core import config_intel
from modules.inference.engines import worker_recycle


@pytest.fixture(autouse=True)
def _limits(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_LIMIT_MB", 6000)
    monkeypatch.setattr(config_intel, "INTEL_WORKER_RECYCLE_REQUESTS", 3)


def test_below_the_limit_nothing_happens():
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    assert policy.after_request(5200.0, True) is None
    assert policy.after_request(5900.0, True) is None


def test_reaching_the_limit_after_growth_recycles(caplog):
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    with caplog.at_level(logging.INFO, logger="modules.inference.engines.worker_recycle"):
        policy.after_request(5200.0, True)
        reason = policy.after_request(6100.0, True)
    assert reason is not None and "6100 MiB >= INTEL_WORKER_GPU_MEM_LIMIT_MB=6000" in reason and "first reading 5200 MiB" in reason
    assert sum("worker GPU memory" in r.getMessage() for r in caplog.records) == 2


def test_a_limit_below_the_models_own_needs_does_not_recycle_every_request():
    """The first reading is already over the limit: without real growth there is nothing to free."""
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    assert policy.after_request(6200.0, True) is None
    assert policy.after_request(6300.0, True) is None
    assert policy.after_request(6460.0, True) is not None


def test_a_limit_of_zero_never_recycles(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_LIMIT_MB", 0)
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    policy.after_request(3000.0, True)
    assert policy.after_request(9000.0, True) is None


def test_without_a_reading_it_counts_word_requests():
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    assert policy.after_request(None, True) is None
    assert policy.after_request(None, False) is None
    assert policy.after_request(None, True) is None
    reason = policy.after_request(None, True)
    assert reason is not None and "3 word-timestamp request(s)" in reason


def test_reset_starts_over():
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    policy.after_request(5200.0, True)
    policy.reset()
    assert policy.first_mb is None and policy.requests == 0 and policy.word_requests == 0


def test_other_engines_are_never_recycled():
    policy = worker_recycle.RecyclePolicy("FASTER-WHISPER")
    policy.after_request(1000.0, True)
    assert policy.after_request(9000.0, True) is None


def test_a_request_count_of_zero_never_recycles(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_WORKER_RECYCLE_REQUESTS", 0)
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    assert all(policy.after_request(None, True) is None for _ in range(10))


def test_a_new_worker_generation_starts_the_count_over():
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    policy.after_request(None, True, generation=1)
    policy.after_request(None, True, generation=1)
    policy.after_request(None, True, generation=2)
    assert (policy.generation, policy.requests, policy.word_requests) == (2, 1, 1)


def test_units_sharing_a_worker_share_one_policy():
    """Requests spread over units still add up to one worker's count."""
    first = worker_recycle.policy_for("INTEL-WHISPER:GPU-test", "INTEL-WHISPER")
    second = worker_recycle.policy_for("INTEL-WHISPER:GPU-test", "INTEL-WHISPER")
    assert first is second
    assert worker_recycle.policy_for("INTEL-WHISPER:NPU-test", "INTEL-WHISPER") is not first
