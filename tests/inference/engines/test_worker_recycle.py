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
    assert reason is not None and "6100 MiB >= limit 6000 MiB (INTEL_WORKER_GPU_MEM_LIMIT_MB)" in reason
    assert "lowest reading 5200 MiB" in reason
    messages = [r.getMessage() for r in caplog.records]
    assert sum("worker GPU memory:" in m for m in messages) == 2
    assert sum("worker GPU memory limit: 6000 MiB (INTEL_WORKER_GPU_MEM_LIMIT_MB)" in m for m in messages) == 1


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
    assert policy.low_mb is None and policy.limit is None and policy.requests == 0 and policy.word_requests == 0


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


def test_growth_is_measured_from_the_lowest_reading_not_the_first():
    """The first reading holds first-request transients; a later, lower one is the real baseline."""
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    assert policy.after_request(5900.0, True) is None  # inflated first reading
    assert policy.after_request(5700.0, True) is None  # settled
    assert policy.low_mb == 5700.0
    reason = policy.after_request(6000.0, True)  # +300 over the settled reading, only +100 over the first
    assert reason is not None and "lowest reading 5700 MiB" in reason


def test_growth_below_the_guard_over_the_lowest_reading_keeps_the_worker():
    policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
    policy.after_request(5800.0, True)
    assert policy.after_request(6050.0, True) is None  # 250 MiB of growth, under the 256 MiB guard


class TestTheLimitSizedFromTheCard:
    """Unset, the limit is the card's reported memory minus the headroom; a set limit wins."""

    @pytest.fixture(autouse=True)
    def _unset(self, monkeypatch):
        monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_LIMIT_MB", None)
        monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_HEADROOM_MB", 284)

    def test_the_a380_gets_5500(self):
        """An Arc A380 reports 6064541696 bytes (5783.6 MiB)."""
        expected = (5500, "card 5784 MiB - INTEL_WORKER_GPU_MEM_HEADROOM_MB=284")
        assert worker_recycle.gpu_mem_limit(worker_recycle.Card(6064541696 / 1024**2)) == expected

    def test_a_larger_card_scales_with_its_memory(self):
        assert worker_recycle.gpu_mem_limit(worker_recycle.Card(15500.0))[0] == 15216

    def test_the_headroom_setting_applies(self, monkeypatch):
        monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_HEADROOM_MB", 1000)
        assert worker_recycle.gpu_mem_limit(worker_recycle.Card(7800.0))[0] == 6800

    @pytest.mark.parametrize("card_mb", [None, 0.0])
    def test_an_unknown_card_falls_back_to_the_a380_limit(self, card_mb):
        assert worker_recycle.gpu_mem_limit(worker_recycle.Card(card_mb)) == (5500, "card memory unknown, the A380 default")

    def test_a_headroom_as_large_as_the_card_never_sizes_above_the_card(self, monkeypatch):
        monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_HEADROOM_MB", 4000)
        limit, source = worker_recycle.gpu_mem_limit(worker_recycle.Card(3900.0))
        assert limit == 3900 and "is not below it" in source

    def test_an_integrated_gpu_falls_back_to_the_a380_limit(self):
        """An iGPU reports a share of system RAM: sized from it, the worker would almost never recycle."""
        limit, source = worker_recycle.gpu_mem_limit(worker_recycle.Card(24000.0, integrated=True))
        assert limit == 5500 and source.startswith("integrated GPU")

    def test_a_set_limit_wins_on_an_integrated_gpu_too(self, monkeypatch):
        monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_LIMIT_MB", 3000)
        assert worker_recycle.gpu_mem_limit(worker_recycle.Card(24000.0, integrated=True)) == (3000, "INTEL_WORKER_GPU_MEM_LIMIT_MB")

    def test_a_set_limit_wins_over_the_card(self, monkeypatch):
        monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_LIMIT_MB", 9000)
        assert worker_recycle.gpu_mem_limit(worker_recycle.Card(15500.0)) == (9000, "INTEL_WORKER_GPU_MEM_LIMIT_MB")

    def test_a_set_limit_of_zero_still_turns_it_off(self, monkeypatch):
        monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_LIMIT_MB", 0)
        policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
        policy.after_request(3000.0, True, card=worker_recycle.Card(5783.6))
        assert policy.after_request(9000.0, True, card=worker_recycle.Card(5783.6)) is None

    def test_the_policy_sizes_once_per_worker_and_logs_where_from(self, caplog):
        policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
        with caplog.at_level(logging.INFO, logger="modules.inference.engines.worker_recycle"):
            policy.after_request(5000.0, True, generation=1, card=worker_recycle.Card(5783.6))
            assert policy.after_request(5400.0, True, generation=1, card=worker_recycle.Card(5783.6)) is None
            assert policy.after_request(5500.0, True, generation=1, card=worker_recycle.Card(5783.6)) is not None
        assert policy.limit == (5500, "card 5784 MiB - INTEL_WORKER_GPU_MEM_HEADROOM_MB=284")
        assert sum("GPU memory limit: 5500 MiB (card 5784 MiB" in r.getMessage() for r in caplog.records) == 1


class TestCountingRecycles:
    """Every recycle is counted across worker generations and logged with its hourly rate."""

    @staticmethod
    def _recycle(policy, generation):
        policy.after_request(4000.0, True, generation=generation)
        return policy.after_request(6500.0, True, generation=generation)

    def test_recycles_are_counted_and_logged_per_hour(self, caplog):
        now = [0.0]
        policy = worker_recycle.RecyclePolicy("INTEL-WHISPER", clock=lambda: now[0])
        with caplog.at_level(logging.INFO, logger="modules.inference.engines.worker_recycle"):
            for generation, at in enumerate([600.0, 1800.0, 5000.0], start=1):
                now[0] = at
                assert self._recycle(policy, generation) is not None
        assert policy.recycles == 3
        lines = [r.getMessage() for r in caplog.records if "worker recycle #" in r.getMessage()]
        # The average is over the real elapsed time, so early frequent recycles show at full rate.
        assert lines[0].endswith("recycle #1: 1 in the last hour, 6.0 per hour over 0.17 h since start.")
        assert lines[1].endswith("recycle #2: 2 in the last hour, 4.0 per hour over 0.50 h since start.")
        # At 5000 s the recycle at 600 s is more than an hour old.
        assert lines[2].endswith("recycle #3: 2 in the last hour, 2.2 per hour over 1.39 h since start.")

    def test_a_recycle_right_after_start_does_not_report_an_absurd_rate(self, caplog):
        now = [0.0]
        policy = worker_recycle.RecyclePolicy("INTEL-WHISPER", clock=lambda: now[0])
        now[0] = 1.0
        with caplog.at_level(logging.INFO, logger="modules.inference.engines.worker_recycle"):
            self._recycle(policy, 1)
        assert any("60.0 per hour" in r.getMessage() for r in caplog.records)

    def test_a_request_that_does_not_recycle_is_not_counted(self):
        policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
        policy.after_request(4000.0, True)
        policy.after_request(4100.0, True)
        assert policy.recycles == 0

    def test_a_count_based_recycle_is_counted_too(self):
        policy = worker_recycle.RecyclePolicy("INTEL-WHISPER")
        for _ in range(3):
            policy.after_request(None, True)
        assert policy.recycles == 1
