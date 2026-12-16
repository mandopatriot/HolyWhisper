"""intel_tokens: the per-window max_new_tokens cap, by language."""

import logging
from argparse import Namespace

import pytest

from modules.core import config_intel
from modules.inference.engines import intel_tokens


@pytest.fixture(autouse=True)
def _caps(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS_EN", 224)
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS", 448)
    intel_tokens.announce.cache_clear()
    yield
    intel_tokens.announce.cache_clear()  # leave announce() able to log for other tests


@pytest.mark.parametrize(
    ("language", "english"),
    [
        ("en", True),
        ("EN", True),
        ("English", True),
        ("<|en|>", True),
        (" en ", True),
        ("en-US", True),
        ("en_GB", True),
        ("en-gb", True),
        ("fr", False),
        ("es-US", False),
        ("eng", False),
        ("", False),
        (None, False),
    ],
)
def test_english_is_recognised_in_every_spelling_the_engine_sees(language, english):
    assert intel_tokens.is_english(language) is english


def test_english_gets_its_own_cap_and_every_other_or_unknown_language_the_general_one():
    assert intel_tokens.cap_for("en") == 224
    assert intel_tokens.cap_for("ru") == 448
    assert intel_tokens.cap_for(None) == 448


def test_apply_sets_the_cap_and_logs_it_at_debug(caplog):
    cfg = Namespace(max_new_tokens=448)
    with caplog.at_level(logging.DEBUG, logger=intel_tokens.__name__):
        assert intel_tokens.apply(cfg, "en") == 224
    assert cfg.max_new_tokens == 224
    assert "max_new_tokens 224 per window (language en)" in caplog.text


def test_a_callers_own_value_wins():
    cfg = Namespace(max_new_tokens=448)
    assert intel_tokens.apply(cfg, "en", requested=300) == 300 and cfg.max_new_tokens == 300


@pytest.mark.parametrize(("requested", "language", "after"), [(None, "en", 224), (None, "de", 448), (300, "en", 300), (448, "en", 448)])
def test_follow_moves_the_cap_to_the_detected_language_unless_the_request_named_one(requested, language, after):
    """A request's own value stays, even 448, which matches the unknown-language cap."""
    cfg = Namespace(max_new_tokens=requested or 448)
    intel_tokens.follow(cfg, language, requested)
    assert cfg.max_new_tokens == after


def test_follow_does_nothing_when_both_caps_are_the_same(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS_EN", 448)
    cfg = Namespace(max_new_tokens=448)
    intel_tokens.follow(cfg, "en")
    assert cfg.max_new_tokens == 448


def test_the_caps_are_announced_at_info_once_per_device(caplog):
    """The first request on each device logs its caps; later ones don't."""
    with caplog.at_level(logging.INFO, logger=intel_tokens.__name__):
        for _ in range(2):
            intel_tokens.apply(Namespace(max_new_tokens=448), "en", device="GPU")
        intel_tokens.apply(Namespace(max_new_tokens=448), "en", device="CPU")
    lines = [r.getMessage() for r in caplog.records if "max_new_tokens per 30 s window" in r.getMessage()]
    assert lines == [
        "[Intel] max_new_tokens per 30 s window on GPU: 224 for English (INTEL_MAX_NEW_TOKENS_EN), 448 otherwise (INTEL_MAX_NEW_TOKENS).",
        "[Intel] max_new_tokens per 30 s window on CPU: 224 for English (INTEL_MAX_NEW_TOKENS_EN), 448 otherwise (INTEL_MAX_NEW_TOKENS).",
    ]


@pytest.mark.parametrize(("device", "cap"), [("CPU", 224), ("cpu", 224), ("GPU", 224), ("GPU.0", 224), ("NPU", 224), (None, 224)])
def test_unset_the_english_cap_follows_the_device(monkeypatch, device, cap):
    """No INTEL_MAX_NEW_TOKENS_EN: 224 on every device (window 8 took the GPU back from 448)."""
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS_EN", None)
    assert intel_tokens.cap_for("en", device) == cap
    assert intel_tokens.cap_for("fr", device) == 448


@pytest.mark.parametrize("device", ["CPU", "GPU", "NPU"])
def test_a_set_english_cap_wins_on_any_device(monkeypatch, device):
    """INTEL_MAX_NEW_TOKENS_EN=300 is 300 whatever the device."""
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS_EN", 300)
    cfg = Namespace(max_new_tokens=448)
    assert intel_tokens.apply(cfg, "en", device=device) == 300 and cfg.max_new_tokens == 300


def test_unset_the_announcement_says_the_device_decides(monkeypatch, caplog):
    """The INFO line names the device's default when nothing is set."""
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS_EN", None)
    with caplog.at_level(logging.INFO, logger=intel_tokens.__name__):
        intel_tokens.apply(Namespace(max_new_tokens=448), "en", device="CPU")
    assert "on CPU: 224 for English (INTEL_MAX_NEW_TOKENS_EN, unset: the device's default)" in caplog.text


@pytest.mark.parametrize(("device", "cap"), [("CPU", 224), ("GPU", 448), ("NPU", 448), (None, 448)])
def test_the_gpu_default_is_one_constant(monkeypatch, device, cap):
    """The per-device path stays: setting ENGLISH_CAP_GPU moves every non-CPU device, and only those."""
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS_EN", None)
    monkeypatch.setattr(intel_tokens, "ENGLISH_CAP_GPU", 448)
    assert intel_tokens.cap_for("en", device) == cap
