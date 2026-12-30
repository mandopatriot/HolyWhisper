"""``true``, ``1``, ``yes`` and ``on`` all switch a setting on.

``ENABLE_LD_PREPROCESSING=1`` and ``ASR_SEGMENT_FIRST=on`` used to switch these default-on settings off,
because some switches knew only the word ``true`` and most others only ``true``, ``1`` and ``yes``.
"""

import importlib.util
import os
from unittest import mock

import pytest
from starlette.datastructures import FormData
from starlette.requests import Request

from modules.api.routes import asr
from modules.core import config_paths

_CONFIG = "modules.core.config"
_SEGMENTS = "modules.core.config_segmentation"
_INTEL = "modules.core.config_intel"

#: module, setting, default. Every one is read into its own name, except DEBUG.
_SWITCHES = [
    (_CONFIG, "AGGRESSIVE_OFFLOAD", False),
    (_CONFIG, "ASR_MULTILINGUAL_SEGMENTATION", True),
    (_CONFIG, "DEBUG", False),
    (_CONFIG, "VERIFY_RUNTIME", True),
    (_CONFIG, "ENABLE_VOCAL_SEPARATION", False),
    (_CONFIG, "SMART_SAMPLING_SEARCH", False),
    (_CONFIG, "ENABLE_LD_PREPROCESSING", True),
    (_CONFIG, "ENABLE_LD_REQUEST_COALESCING", True),
    (_CONFIG, "SUBTITLE_PROMO_ENABLED", False),
    (_SEGMENTS, "ASR_SEGMENT_FIRST", True),
    (_SEGMENTS, "ASR_SEGMENT_LANGUAGES", True),
    (_SEGMENTS, "ASR_FORCE_TRANSCRIPTION", False),
    (_INTEL, "INTEL_WORD_TIMESTAMPS", False),
    (_INTEL, "INTEL_KEEP_DRIFTED_GRID_WORDS", False),
    (_INTEL, "INTEL_GPU_BEAM_SEARCH", False),
    ("modules.core.config_intel_timing", "INTEL_SEGMENT_TIMING", True),
    ("modules.core.config_subtitles", "SUBTITLE_DEFAULT_LAYOUT", True),
    ("modules.core.config_speech_check", "SPEECH_CHECK", True),
    ("modules.core.config_sung", "SUNG_LINES_MARKS", True),
    ("modules.core.config_metrics", "METRICS_ENABLED", False),
]


def _read(module: str, setting: str, raw: str | None) -> bool:
    """What a fresh copy of the module reads for the setting; the imported module stays as it is."""
    env = {key: value for key, value in os.environ.items() if key != setting}
    if raw is not None:
        env[setting] = raw
    spec = importlib.util.find_spec(module)
    copy = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env, clear=True):
        spec.loader.exec_module(copy)
    return vars(copy)["DEBUG_MODE" if setting == "DEBUG" else setting]


@pytest.mark.parametrize(("module", "setting", "default"), _SWITCHES, ids=[row[1] for row in _SWITCHES])
def test_every_word_for_on_switches_it_on(module, setting, default):
    """The four words for on count in any case, other values are off as before, and unset is the default."""
    assert all(_read(module, setting, raw) is True for raw in ("true", "True", "1", "yes", "on"))
    assert not any(_read(module, setting, raw) for raw in ("false", "0", "no", "off", ""))
    assert _read(module, setting, None) is default


@pytest.mark.parametrize(
    ("setting", "asked", "expected"),
    [("1", "", True), ("on", "", True), ("off", "", False), ("1", "false", False)]
    + [("off", word, True) for word in ("true", "1", "yes", "On")]
    + [("on", word, False) for word in ("0", "no", "off", "2")],
)
def test_word_highlighting_takes_the_same_words_and_a_request_wins(setting, asked, expected):
    """SUBTITLE_HIGHLIGHT_WORDS is read per request, and only when the request doesn't say."""
    request = Request({"type": "http", "path": "/asr", "query_string": f"subtitle_highlight_words={asked}".encode(), "headers": []})
    with mock.patch.dict(os.environ, {"SUBTITLE_HIGHLIGHT_WORDS": setting}):
        assert asr.get_request_params(request, FormData())["subtitle_highlight_words"] is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), (" On ", True), ("YES", True), ("1", True), ("false", False), ("Off", False), ("no", False), ("0", False)]
    + [(value, None) for value in ("", None, "auto", "2", "enabled")],
)
def test_a_switch_word_is_on_off_or_neither(value, expected):
    """What neither switches on nor off is left to the caller."""
    assert config_paths.switch_word(value) is expected


@pytest.mark.parametrize(
    ("engines", "separation", "expected"),
    [(word, None, (False, False)) for word in ("0", "false", "no", "off")]
    + [(None, None, (True, True)), ("", "", (True, True)), ("on", "", (True, True)), ("2", "2", (True, True))]
    + [("off", "on", (False, True)), ("", "off", (True, False)), ("off", "", (False, False))],
)
def test_the_isolation_switches_are_on_unless_switched_off(engines, separation, expected):
    """An empty ASR_ISOLATE_PREPROCESSING follows ASR_ISOLATE_ENGINES, and an unreadable value of either is on."""
    env = {"ASR_ISOLATE_ENGINES": engines, "ASR_ISOLATE_PREPROCESSING": separation}
    spec = importlib.util.find_spec(_CONFIG)
    copy = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, {name: value for name, value in env.items() if value is not None}):
        for name in (name for name, value in env.items() if value is None):
            os.environ.pop(name, None)
        spec.loader.exec_module(copy)
    assert (copy.ISOLATE_ENGINES, copy.ISOLATE_PREPROCESSING) == expected
