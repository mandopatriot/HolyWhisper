"""INTEL_WORD_LEAD_SEC: the steady DTW lead added back to INTEL word times."""

import importlib
import os
import re
from pathlib import Path
from unittest import mock

import pytest

from modules.core import config_intel


@pytest.fixture(autouse=True)
def _reload_after():
    yield
    importlib.reload(config_intel)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 0.17), ("", 0.17), ("0", 0.0), ("0.12", 0.12), ("0.5", 0.5), ("0.51", 0.17), ("-0.1", 0.17), ("late", 0.17), ("nan", 0.17)],
)
def test_lead_parses_and_refuses_meaningless_values(raw, expected):
    """0 turns the correction off; values outside 0-0.5 s fall back to the default."""
    env = {key: value for key, value in os.environ.items() if key != "INTEL_WORD_LEAD_SEC"}
    if raw is not None:
        env["INTEL_WORD_LEAD_SEC"] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        reloaded = importlib.reload(config_intel)
    assert reloaded.INTEL_WORD_LEAD_SEC == pytest.approx(expected)


def test_compose_forwards_the_lead_empty_by_default():
    """docker-compose.yml forwards the setting empty by default, so each model keeps its own lead.

    A default of 0.17 there would set it for every deployment and give turbo large-v3's lead.
    """
    text = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    match = re.search(r"- INTEL_WORD_LEAD_SEC=\$\{INTEL_WORD_LEAD_SEC:-([^}]*)\}", text)
    assert match is not None
    assert match.group(1) == ""


@pytest.mark.parametrize(("raw", "is_set"), [(None, False), ("", False), ("  ", False), ("0.17", True), ("0", True)])
def test_only_a_value_counts_as_set(raw, is_set):
    """Unset or empty leaves each model its own lead; any value, 0 included, applies to every model."""
    env = {key: value for key, value in os.environ.items() if key != "INTEL_WORD_LEAD_SEC"}
    if raw is not None:
        env["INTEL_WORD_LEAD_SEC"] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        reloaded = importlib.reload(config_intel)
    assert reloaded.INTEL_WORD_LEAD_SET is is_set


@pytest.mark.parametrize(("raw", "expected"), [(None, False), ("", False), ("false", False), ("true", True), ("1", True)])
def test_keep_drifted_grid_words_is_off_unless_asked(raw, expected):
    """Off by default and for anything but a true value."""
    env = {key: value for key, value in os.environ.items() if key != "INTEL_KEEP_DRIFTED_GRID_WORDS"}
    if raw is not None:
        env["INTEL_KEEP_DRIFTED_GRID_WORDS"] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        reloaded = importlib.reload(config_intel)
    assert reloaded.INTEL_KEEP_DRIFTED_GRID_WORDS is expected


def test_compose_forwards_keep_drifted_grid_words_off():
    """docker-compose.yml forwards the setting, off by default like the code."""
    text = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    assert "- INTEL_KEEP_DRIFTED_GRID_WORDS=${INTEL_KEEP_DRIFTED_GRID_WORDS:-false}" in text


@pytest.mark.parametrize(
    ("name", "raw", "expected"),
    [
        ("INTEL_WORKER_GPU_MEM_LIMIT_MB", None, None),
        ("INTEL_WORKER_GPU_MEM_LIMIT_MB", "", None),
        ("INTEL_WORKER_GPU_MEM_LIMIT_MB", "0", 0),
        ("INTEL_WORKER_GPU_MEM_LIMIT_MB", "12000", 12000),
        ("INTEL_WORKER_GPU_MEM_LIMIT_MB", "5500.7", 5500),
        ("INTEL_WORKER_GPU_MEM_LIMIT_MB", "-5", None),
        ("INTEL_WORKER_GPU_MEM_LIMIT_MB", "lots", None),
        ("INTEL_WORKER_GPU_MEM_LIMIT_MB", "nan", None),
        ("INTEL_WORKER_GPU_MEM_HEADROOM_MB", None, 284),
        ("INTEL_WORKER_GPU_MEM_HEADROOM_MB", "0", 0),
        ("INTEL_WORKER_GPU_MEM_HEADROOM_MB", "1000", 1000),
        ("INTEL_WORKER_GPU_MEM_HEADROOM_MB", "-1", 284),
        ("INTEL_WORKER_RECYCLE_REQUESTS", None, 50),
        ("INTEL_WORKER_RECYCLE_REQUESTS", "0", 0),
        ("INTEL_WORKER_RECYCLE_REQUESTS", "many", 50),
    ],
)
def test_worker_recycle_settings_parse_with_their_defaults(name, raw, expected):
    """Whole numbers. 0 turns the limit or the request count off; a headroom of 0 reserves nothing.

    Anything unusable falls back to the default; for the limit that means sized from the card.
    """
    env = {key: value for key, value in os.environ.items() if key != name}
    if raw is not None:
        env[name] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        reloaded = importlib.reload(config_intel)
    assert getattr(reloaded, name) == expected


@pytest.mark.parametrize(
    ("name", "default"),
    [("INTEL_WORKER_GPU_MEM_LIMIT_MB", ""), ("INTEL_WORKER_GPU_MEM_HEADROOM_MB", "284"), ("INTEL_WORKER_RECYCLE_REQUESTS", "50")],
)
def test_compose_forwards_the_worker_recycle_settings(name, default):
    """docker-compose.yml forwards the settings with the code's defaults (an empty limit: sized from the card)."""
    text = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"- {name}=${{{name}:-{default}}}" in text


@pytest.mark.parametrize(
    ("name", "raw", "expected"),
    [
        ("INTEL_MAX_NEW_TOKENS_EN", None, None),
        ("INTEL_MAX_NEW_TOKENS_EN", "", None),
        ("INTEL_MAX_NEW_TOKENS_EN", "224", 224),
        ("INTEL_MAX_NEW_TOKENS_EN", " 448 ", 448),
        ("INTEL_MAX_NEW_TOKENS_EN", "1", 1),
        ("INTEL_MAX_NEW_TOKENS_EN", "0", None),
        ("INTEL_MAX_NEW_TOKENS_EN", "449", None),
        ("INTEL_MAX_NEW_TOKENS_EN", "200.5", None),
        ("INTEL_MAX_NEW_TOKENS_EN", "lots", None),
        ("INTEL_MAX_NEW_TOKENS", None, 448),
        ("INTEL_MAX_NEW_TOKENS", "300", 300),
        ("INTEL_MAX_NEW_TOKENS", "-5", 448),
        ("INTEL_MAX_NEW_TOKENS", "nan", 448),
    ],
)
def test_token_caps_parse_whole_numbers_from_1_to_448(name, raw, expected):
    """448 is Whisper's own limit, so no cap. English unset or invalid is None (the device decides); others fall back to 448."""
    env = {key: value for key, value in os.environ.items() if key != name}
    if raw is not None:
        env[name] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        reloaded = importlib.reload(config_intel)
    assert getattr(reloaded, name) == expected


def test_an_invalid_english_cap_says_why_it_was_ignored(caplog):
    """The warning names the setting and what applies instead."""
    with mock.patch.dict(os.environ, {"INTEL_MAX_NEW_TOKENS_EN": "200.5"}):
        with caplog.at_level("WARNING"):
            importlib.reload(config_intel)
    expected = "INTEL_MAX_NEW_TOKENS_EN=200.5 is not a whole number of tokens from 1 to 448; using the default for the device and model"
    assert expected in caplog.text


@pytest.mark.parametrize(("name", "default"), [("INTEL_MAX_NEW_TOKENS_EN", ""), ("INTEL_MAX_NEW_TOKENS", "448")])
def test_compose_forwards_the_token_caps(name, default):
    """docker-compose.yml forwards both caps with the code's defaults."""
    text = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"- {name}=${{{name}:-{default}}}" in text
