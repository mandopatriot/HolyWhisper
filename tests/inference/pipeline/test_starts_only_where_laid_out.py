"""Corrected starts belong to the server's own layout. A client that sets the width or wants words highlighted gets the engine's times."""

import pytest

from modules.api.routes import asr
from modules.core import config, config_subtitles, engine_registry, utils
from modules.inference.pipeline import speech_starts

SECONDS = 60.0
#: INTEL-WHISPER: "Oh," was said at 10.0 s and timed after the pause, and "So" was said before its segment starts.
LINES = [
    (10.0, [("Oh,", 11.4, 11.6), ("look", 11.6, 11.8), ("at", 11.8, 11.9), ("that.", 11.9, 12.2)]),
    (21.0, [("So", 20.2, 20.4), ("you're", 20.4, 20.7), ("never", 20.7, 21.0), ("tired.", 21.0, 21.4)]),
]
STARTS, VOICED = [10.4, 11.7, 20.4], [(10.2, 10.6), (11.5, 12.2), (20.2, 21.4)]


@pytest.fixture(autouse=True)
def _own_request(monkeypatch):
    """Each test is its own request, without the promo card."""
    monkeypatch.setattr(config, "SUBTITLE_PROMO_ENABLED", False)
    utils.THREAD_CONTEXT.reset()
    yield
    utils.THREAD_CONTEXT.reset()


def _answer():
    segments = []
    for start, words in LINES:
        spoken = [{"word": f" {text}", "start": begin, "end": end} for text, begin, end in words]
        segments.append({"start": start, "end": words[-1][2], "text": "".join(word["word"] for word in spoken), "words": spoken})
    return {"segments": segments, "video_duration_sec": SECONDS, "language": "en"}


def _written(**params):
    """The subtitle /asr answers with."""
    speech_starts.begin(engine_registry.ENGINE_INTEL_WHISPER)
    speech_starts.note((SECONDS, list(STARTS), [[round(low / 0.032), round(high / 0.032)] for low, high in VOICED]))
    return asr.build_response(_answer(), {"output_format": "srt", **params}, {}, "/films/film.mkv", 0.0).body.decode()


@pytest.mark.parametrize("fmt", ["srt", "vtt"])
@pytest.mark.parametrize("own", [{"max_line_width": 42}, {"subtitle_highlight_words": True}], ids=["own width", "highlighted words"])
def test_a_client_with_its_own_layout_gets_the_engines_times(monkeypatch, own, fmt):
    """The same text with the repair on and off."""
    on = _written(word_timestamps=True, output_format=fmt, **own)
    monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_LATE_STARTS", False)
    assert on == _written(word_timestamps=True, output_format=fmt, **own)


@pytest.mark.parametrize("fmt", ["srt", "vtt"])
def test_the_servers_own_layout_gets_the_corrected_starts(monkeypatch, fmt):
    """Both lines start where they were heard, and later without the repair."""
    on = _written(output_format=fmt)
    monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_LATE_STARTS", False)
    assert on != _written(output_format=fmt)
