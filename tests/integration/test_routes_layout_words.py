"""/asr asks the engine for word timings when the server lays the subtitles out."""

import importlib
from unittest import mock

import pytest

from modules.api.routes.asr import get_request_params
from modules.core import config_subtitles


def _params(query):
    request = mock.MagicMock()
    request.query_params = query
    request.url.path = "/asr"
    return get_request_params(request, {})


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ({"output": "srt", "encode": "false"}, True),
        ({"output": "vtt"}, True),
        ({"output": "json"}, False),
        ({"output": "txt"}, False),
        ({"output": "srt", "max_line_width": "60"}, False),
    ],
)
def test_word_timings_requested_only_for_laid_out_subtitles(query, expected):
    """Bazarr's SRT request gets words; formats or widths the layout does not touch do not."""
    with (
        mock.patch.multiple("modules.core.config_subtitles", SUBTITLE_DEFAULT_LAYOUT=True, SUBTITLE_LAYOUT_WORDS=True),
        mock.patch("modules.core.config.ASR_ENGINE", "INTEL-WHISPER"),
    ):
        assert _params(query)["word_timestamps"] is expected


def test_layout_words_switch_off_leaves_the_request_alone():
    """SUBTITLE_LAYOUT_WORDS=false keeps word timings off unless the request asks."""
    with mock.patch.multiple("modules.core.config_subtitles", SUBTITLE_DEFAULT_LAYOUT=True, SUBTITLE_LAYOUT_WORDS=False):
        assert _params({"output": "srt"})["word_timestamps"] is False


def test_layout_off_leaves_the_request_alone():
    """With the default layout off there is nothing to time, so no words are asked for."""
    with mock.patch.multiple("modules.core.config_subtitles", SUBTITLE_DEFAULT_LAYOUT=False, SUBTITLE_LAYOUT_WORDS=True):
        assert _params({"output": "srt"})["word_timestamps"] is False


def test_an_explicit_request_for_words_is_kept():
    """A request that asks for words keeps them whatever the layout does."""
    with mock.patch.multiple("modules.core.config_subtitles", SUBTITLE_DEFAULT_LAYOUT=False, SUBTITLE_LAYOUT_WORDS=False):
        assert _params({"output": "json", "word_timestamps": "true"})["word_timestamps"] is True


def test_an_explicit_false_is_kept():
    """A request that turns word timings off keeps them off, layout or not."""
    with mock.patch.multiple("modules.core.config_subtitles", SUBTITLE_DEFAULT_LAYOUT=True, SUBTITLE_LAYOUT_WORDS=True):
        assert _params({"output": "srt", "word_timestamps": "false"})["word_timestamps"] is False


def test_whisperx_is_never_asked_for_words():
    """WhisperX returns no words and warns about the option, so the layout does not ask."""
    with (
        mock.patch.multiple("modules.core.config_subtitles", SUBTITLE_DEFAULT_LAYOUT=True, SUBTITLE_LAYOUT_WORDS=True),
        mock.patch("modules.core.config.ASR_ENGINE", "WHISPERX"),
    ):
        assert _params({"output": "srt"})["word_timestamps"] is False


@pytest.mark.parametrize(
    ("engine", "intel_words", "device", "expected"),
    [
        ("INTEL-WHISPER", True, "GPU", True),
        ("INTEL-WHISPER", False, "GPU", False),
        ("FASTER-WHISPER", True, "CPU", True),  # measured on the five CPU titles
        ("FASTER-WHISPER", False, "CPU", True),
        ("FASTER-WHISPER", True, "CUDA", False),  # not measured on a GPU
        ("PARAKEET", True, "CPU", False),
    ],
)
def test_layout_words_are_auto_by_default(monkeypatch, engine, intel_words, device, expected):
    """The shipped default asks for words on INTEL-WHISPER with INTEL_WORD_TIMESTAMPS on and on FASTER-WHISPER on the CPU."""
    monkeypatch.delenv("SUBTITLE_LAYOUT_WORDS", raising=False)
    try:
        reloaded = importlib.reload(config_subtitles)
        assert reloaded.SUBTITLE_LAYOUT_WORDS is None
        with (
            mock.patch("modules.core.config_subtitles.SUBTITLE_DEFAULT_LAYOUT", True),
            mock.patch("modules.core.config.ASR_ENGINE", engine),
            mock.patch("modules.core.config.DEVICE", device),
            mock.patch("modules.core.config.HYBRID_ENGINES", False, create=True),
            mock.patch("modules.core.config_intel.INTEL_WORD_TIMESTAMPS", intel_words),
        ):
            assert _params({"output": "srt", "encode": "false"})["word_timestamps"] is expected
    finally:
        monkeypatch.undo()
        importlib.reload(config_subtitles)


@pytest.mark.parametrize(("raw", "expected"), [("auto", None), ("", None), ("true", True), ("YES", True), ("false", False), ("0", False)])
def test_layout_words_setting_parses(monkeypatch, raw, expected):
    """auto (or empty) is None; the usual true and false spellings are kept."""
    monkeypatch.setenv("SUBTITLE_LAYOUT_WORDS", raw)
    try:
        assert importlib.reload(config_subtitles).SUBTITLE_LAYOUT_WORDS is expected
    finally:
        monkeypatch.undo()
        importlib.reload(config_subtitles)


def test_auto_does_not_ask_in_hybrid_mode():
    """The unit is chosen later, so a hybrid request may be decoded by another engine: auto stays to the measured case."""
    with (
        mock.patch.multiple("modules.core.config_subtitles", SUBTITLE_DEFAULT_LAYOUT=True, SUBTITLE_LAYOUT_WORDS=None),
        mock.patch("modules.core.config.ASR_ENGINE", "FASTER-WHISPER"),
        mock.patch("modules.core.config.DEVICE", "CPU"),
        mock.patch("modules.core.config.HYBRID_ENGINES", True, create=True),
        mock.patch("modules.core.config_intel.INTEL_WORD_TIMESTAMPS", True),
    ):
        assert _params({"output": "srt"})["word_timestamps"] is False
