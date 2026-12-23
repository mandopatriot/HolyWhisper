"""A cue whose segment has a HEARD_START starts there and ends where it would have (modules/core/subtitle_layout.py)."""

import pytest

from modules.core import config_subtitles, subtitle_layout
from modules.core.subtitle_layout import HEARD_START

_ALL = frozenset({"pauses", "hold", "fragments"})


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """The shipped limits, with every rule on."""
    limits = {"MIN_DURATION": 1.0, "MAX_CPS": 20.0, "MAX_DURATION": 5.0, "MIN_GAP": 0.084, "READABILITY": _ALL}
    for name, value in limits.items():
        monkeypatch.setattr(config_subtitles, f"SUBTITLE_{name}", value)


def _cues(*segments):
    """The start and end of each cue, and that none carries the key any more."""
    cues = subtitle_layout.lay_out([dict(segment) for segment in segments], max_line_width=42, max_lines=2)
    assert not any(HEARD_START in cue for cue in cues)
    return [(cue["start"], cue["end"]) for cue in cues]


def _segment(start, end, text, heard=None):
    return {"start": start, "end": end, "text": text} | ({} if heard is None else {HEARD_START: heard})


def test_only_the_start_moves():
    """An end from the reading time counts from the start the words gave: a start 1 s earlier doesn't take the line off earlier."""
    text = "And heck you could fill two internets with what I don't know about football"
    assert _cues(_segment(20.0, 22.0, text)) == [(20.0, 23.75)]
    assert _cues(_segment(20.0, 22.0, text, heard=19.0)) == [(19.0, 23.75)]


def test_at_the_maximum_duration_the_start_gives_way_and_the_end_stays():
    """The line would last 6 s. It keeps its end and starts 5 s before it."""
    assert _cues(_segment(20.0, 24.0, "And then you find yourself", heard=18.3)) == [(19.3, 24.3)]


def test_a_line_of_the_maximum_duration_stays():
    """It has no room to start earlier, so nothing moves."""
    assert _cues(_segment(20.0, 27.0, "And then you find yourself", heard=18.0)) == [(20.0, 25.0)]


def test_the_line_before_keeps_its_time():
    """The start goes back to the gap after the line before, not into it."""
    line = _segment(14.0, 16.0, "Uh, here's the thing.", heard=11.0)
    assert _cues(_segment(10.0, 12.0, "What's up with you?"), line) == [(10.0, 12.3), (12.384, 16.3)]


def test_a_start_after_the_first_word_moves_nothing():
    """The start only ever goes earlier."""
    assert _cues(_segment(20.0, 22.0, "Uh, here's the thing.", heard=20.4)) == [(20.0, 22.3)]


def test_nothing_starts_before_the_film():
    """The detector's start less its lag can be under zero."""
    assert _cues(_segment(0.9, 2.0, "Uh, here's the thing.", heard=-0.1)) == [(0.0, 2.3)]


def test_only_the_first_cue_of_a_long_segment_moves():
    """The key is about the segment's first word. The words after a long pause in the segment keep their start."""
    times = [(20.0, 20.4), (20.4, 20.8), (20.8, 21.0), (21.0, 21.4), (26.0, 26.4), (26.4, 26.8), (26.8, 27.4)]
    segment = _segment(20.0, 27.4, "Uh, here's the thing. My dad left.")
    segment["words"] = [{"word": f" {word}", "start": a, "end": b} for word, (a, b) in zip(segment["text"].split(), times)]
    before, moved = _cues(segment), _cues(segment | {HEARD_START: 19.5})
    assert [start for start, _ in before] == [20.0, 26.0]
    assert moved == [(19.5, before[0][1]), before[1]]


def test_a_line_joined_to_the_one_before_starts_with_that_one():
    """Two short lines share a cue. The second one's start isn't the cue's."""
    assert _cues(_segment(10.0, 10.4, "What's up?"), _segment(10.6, 11.6, "Uh, wait.", heard=10.1)) == [(10.0, 11.9)]
