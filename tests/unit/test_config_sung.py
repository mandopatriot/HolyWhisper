"""config_sung: the SUNG_LINES mode and thresholds, and their compose passthrough."""

import importlib
import logging
import os
from pathlib import Path
from unittest import mock

import pytest
import yaml

from modules.core import config_sung


@pytest.fixture(autouse=True)
def _reload_after():
    yield
    importlib.reload(config_sung)


def _reloaded(name, raw):
    """The setting after a reload with only ``name`` changed in the environment."""
    env = {key: value for key, value in os.environ.items() if key != name}
    if raw is not None:
        env[name] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        return getattr(importlib.reload(config_sung), name)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "auto"),
        ("", "auto"),
        ("auto", "auto"),
        ("always", "always"),
        ("never", "never"),
        (" Never ", "never"),
        ("ALWAYS", "always"),
        ("off", "never"),
        ("False", "never"),
        ("0", "never"),
        ("no", "never"),
        ("true", "auto"),
    ],
)
def test_the_mode_is_auto_always_or_never(raw, expected):
    """Unset is auto; anything unrecognised falls back to auto. A plain false turns it off, a plain true doesn't say which."""
    assert _reloaded("SUNG_LINES", raw) == expected


def test_an_unknown_mode_says_so_without_repeating_the_value(caplog):
    """The warning names the choices, not the request text."""
    with caplog.at_level(logging.WARNING):
        assert config_sung.mode_from("sometimes") == "auto"
    assert "SUNG_LINES and a request's sung_lines accept auto, always or never; using auto." in caplog.text
    assert "sometimes" not in caplog.text


def test_a_request_value_falls_back_to_the_given_default():
    """mode_from with a default: the request path."""
    assert config_sung.mode_from(None, "never") == "never"
    assert config_sung.mode_from("", "always") == "always"
    assert config_sung.mode_from("auto", "never") == "auto"
    assert config_sung.mode_from("bogus", "never") == "never"


@pytest.mark.parametrize("value", ["false", "0", "no", "off", False])
def test_a_request_can_turn_it_off_with_a_plain_false(caplog, value):
    """Without a warning, whatever the server's own mode is. The last one is a JSON body's."""
    assert config_sung.mode_from(value, "always") == "never"
    assert not caplog.text


@pytest.mark.parametrize(
    ("name", "raw", "expected"),
    [
        ("SUNG_LINES_RATIO", None, -0.75),
        ("SUNG_LINES_RATIO", "-1.25", -1.25),
        ("SUNG_LINES_RATIO", "0", 0.0),
        ("SUNG_LINES_RATIO", "9", -0.75),
        ("SUNG_LINES_RATIO", "low", -0.75),
        ("SUNG_LINES_MATCH", None, 0.35),
        ("SUNG_LINES_MATCH", "0.5", 0.5),
        ("SUNG_LINES_MATCH", "1.5", 0.35),
        ("SUNG_LINES_KEEP_SPEECH", None, 0.15),
        ("SUNG_LINES_KEEP_SPEECH", "1", 1.0),
        ("SUNG_LINES_KEEP_SPEECH", "-0.1", 0.15),
        ("SUNG_LINES_MIN_RUN_SEC", None, 6.0),
        ("SUNG_LINES_MIN_RUN_SEC", "0", 0.0),
        ("SUNG_LINES_MIN_RUN_SEC", "8.5", 8.5),
        ("SUNG_LINES_MIN_RUN_SEC", "-1", 6.0),
        ("SUNG_LINES_RECOVER", None, 0.1),
        ("SUNG_LINES_RECOVER", "0", 0.0),
        ("SUNG_LINES_RECOVER", "0.05", 0.05),
        ("SUNG_LINES_RECOVER", "2", 0.1),
        ("SUNG_LINES_RECOVER_SPEECH", None, 0.0),
        ("SUNG_LINES_RECOVER_SPEECH", "0", 0.0),
        ("SUNG_LINES_RECOVER_SPEECH", "0.5", 0.5),
        ("SUNG_LINES_MIN_AUDIO_SEC", None, 600.0),
        ("SUNG_LINES_MIN_AUDIO_SEC", "0", 0.0),
        ("SUNG_LINES_MIN_AUDIO_SEC", "1800", 1800.0),
        ("SUNG_LINES_MIN_AUDIO_SEC", "nan", 600.0),
        ("SUNG_LINES_TAGGER_STEP_SEC", None, 1.0),
        ("SUNG_LINES_TAGGER_STEP_SEC", "0.5", 0.5),
        ("SUNG_LINES_TAGGER_STEP_SEC", "1", 1.0),
        ("SUNG_LINES_TAGGER_STEP_SEC", "0.75", 1.0),
        ("SUNG_LINES_TAGGER_STEP_SEC", "0.25", 1.0),
        ("SUNG_LINES_TAGGER_STEP_SEC", "2", 1.0),
    ],
)
def test_thresholds_parse_with_their_defaults(name, raw, expected):
    """Out-of-range and unusable values fall back to the default."""
    assert _reloaded(name, raw) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("name", "default"),
    [
        ("SUNG_LINES", "auto"),
        ("SUNG_LINES_DROP_BACKGROUND", "false"),
        ("SUNG_LINES_MARKS", "true"),
        ("SUNG_LINES_RATIO", "-0.75"),
        ("SUNG_LINES_MATCH", "0.35"),
        ("SUNG_LINES_KEEP_SPEECH", "0.15"),
        ("SUNG_LINES_MIN_RUN_SEC", "6"),
        ("SUNG_LINES_RECOVER", "0.1"),
        ("SUNG_LINES_RECOVER_SPEECH", "0"),
        ("SUNG_LINES_MIN_AUDIO_SEC", "600"),
        ("SUNG_LINES_TAGGER_STEP_SEC", "1.0"),
        ("SUNG_LINES_TAGGER_DURING_ISOLATION", "true"),
        ("SUNG_LINES_MARK_SHORT_RUN_SEC", "10"),
        ("SUNG_LINES_MARK_SHORT_RATIO", "0"),
    ],
)
def test_compose_forwards_every_setting_with_the_codes_default(name, default):
    """The whisper-pro-asr service's environment passes each one through with the same default."""
    compose = yaml.safe_load((Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8"))
    assert f"{name}=${{{name}:-{default}}}" in compose["services"]["whisper-pro-asr"]["environment"]


@pytest.mark.parametrize(("raw", "expected"), [(None, True), ("true", True), ("on", True), ("false", False), ("0", False)])
def test_the_tagger_runs_during_isolation_unless_turned_off(raw, expected):
    """SUNG_LINES_TAGGER_DURING_ISOLATION is on by default."""
    assert _reloaded("SUNG_LINES_TAGGER_DURING_ISOLATION", raw) is expected


def test_a_tagger_step_between_the_two_allowed_values_says_so(caplog):
    """0.75 is inside the range but is neither step the tagger was measured at."""
    with caplog.at_level(logging.WARNING):
        assert _reloaded("SUNG_LINES_TAGGER_STEP_SEC", "0.75") == 1.0
    assert "SUNG_LINES_TAGGER_STEP_SEC=0.75 is not 0.5 or 1.0; using 1.0." in caplog.text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, False), ("", False), ("false", False), ("true", True), (" Yes ", True), ("1", True), ("on", True), ("2", False)],
)
def test_dropping_background_songs_is_off_unless_asked_for(raw, expected):
    """SUNG_LINES_DROP_BACKGROUND: true, 1, yes or on turn it on; anything else leaves it off."""
    assert _reloaded("SUNG_LINES_DROP_BACKGROUND", raw) is expected
