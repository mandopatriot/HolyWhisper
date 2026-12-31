"""A cue whose segment has a HEARD_START starts there and ends where it would have (modules/core/subtitle_layout.py, subtitle_times.py)."""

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
    text = "And gosh you could line two corridors with what I can't tell about swimming"
    assert _cues(_segment(20.0, 22.0, text)) == [(20.0, 23.75)]
    assert _cues(_segment(20.0, 22.0, text, heard=19.0)) == [(19.0, 23.75)]


def test_at_the_maximum_duration_the_start_gives_way_and_the_end_stays():
    """The line would last 6 s. It keeps its end and starts 5 s before it."""
    assert _cues(_segment(20.0, 24.0, "And then you find yourself", heard=18.3)) == [(19.3, 24.3)]


def test_a_line_of_the_maximum_duration_stays():
    """It has no room to start earlier, so nothing moves."""
    assert _cues(_segment(20.0, 27.0, "And then you find yourself", heard=18.0)) == [(20.0, 25.0)]


@pytest.mark.parametrize(
    ("before", "heard", "expected"),
    [
        ((10.0, 12.0, "What's up with you?"), 11.0, [(10.0, 12.0), (12.084, 15.3)]),
        ((10.0, 12.0, "What's up with you?"), 12.2, [(10.0, 12.116), (12.2, 15.3)]),
        ((10.0, 12.0, "I told you we were never going to make it to the station in time"), 12.2, [(10.0, 12.116), (12.2, 15.3)]),
        ((10.0, 10.3, "Good."), 11.0, [(10.0, 10.916), (11.0, 15.3)]),
        ((10.0, 10.3, "Good."), 10.6, [(10.0, 10.8), (10.884, 15.3)]),
        ((10.0, 12.0, "What's up with you?"), 12.6, [(10.0, 12.516), (12.6, 15.3)]),
    ],
    ids=[
        "heard before it ends",
        "after it",
        "before it's read",
        "before it's up for 1 s",
        "before it's up for 0.8 s",
        "a pause that is closed",
    ],
)
def test_the_line_before_makes_room_once_it_is_said(before, heard, expected):
    """Not for the time it was only held up for: the text of the late line is already spoken."""
    assert _cues(_segment(*before), _segment(13.0, 15.0, "Uh, that's the train.", heard=heard)) == expected


def test_two_late_lines_in_a_row_both_start_when_heard():
    """The first one's 0.8 s count from where it starts now. From its old start the second would come 0.88 s later than it could."""
    first, second = _segment(11.0, 11.3, "Good.", heard=10.0), _segment(13.0, 15.0, "Uh, that's the train.", heard=11.4)
    assert _cues(first, second) == [(10.0, 11.316), (11.4, 15.3)]


def test_a_late_line_held_by_the_one_before_keeps_its_own_time():
    """The middle line was heard while the first one is up, so it starts after that. Its 0.8 s count from there, not from 11.0."""
    middle, last = _segment(12.5, 12.6, "Good.", heard=11.0), _segment(15.0, 17.0, "Uh, that's the train.", heard=12.65)
    assert _cues(_segment(10.0, 12.0, "What's up with you?"), middle, last) == [(10.0, 12.0), (12.084, 12.884), (12.968, 17.3)]


def test_a_line_that_cannot_start_as_early_as_it_was_heard_takes_no_time_from_the_one_before():
    """With its 5 s it starts at 13.3 s at the earliest, so the line before keeps its reading time of 2.75 s."""
    before = _segment(10.0, 11.0, "I told you we were never going to make it to the station")
    assert _cues(before, _segment(14.0, 18.0, "And then you find yourself", heard=11.5)) == [(10.0, 12.916), (13.3, 18.3)]


def test_a_start_after_the_first_word_moves_nothing():
    """The start only ever goes earlier."""
    assert _cues(_segment(20.0, 22.0, "Uh, that's the train.", heard=20.4)) == [(20.0, 22.3)]


def test_nothing_starts_before_the_film():
    """The detector's start less its lag can be under zero."""
    assert _cues(_segment(0.9, 2.0, "Uh, that's the train.", heard=-0.1)) == [(0.0, 2.3)]


def test_only_the_first_cue_of_a_long_segment_moves():
    """The key is about the segment's first word. The words after a long pause in the segment keep their start."""
    times = [(20.0, 20.4), (20.4, 20.8), (20.8, 21.0), (21.0, 21.4), (26.0, 26.4), (26.4, 26.8), (26.8, 27.4)]
    segment = _segment(20.0, 27.4, "Uh, that's the train. My bus left.")
    segment["words"] = [{"word": f" {word}", "start": a, "end": b} for word, (a, b) in zip(segment["text"].split(), times)]
    before, moved = _cues(segment), _cues(segment | {HEARD_START: 19.5})
    assert [start for start, _ in before] == [20.0, 26.0]
    assert moved == [(19.5, before[0][1]), before[1]]


def test_a_line_joined_to_the_one_before_starts_with_that_one():
    """Two short lines share a cue. The second one's start isn't the cue's."""
    assert _cues(_segment(10.0, 10.4, "What's up?"), _segment(10.6, 11.6, "Uh, wait.", heard=10.1)) == [(10.0, 11.9)]


def test_a_line_with_room_from_its_heard_start_keeps_a_cue_of_its_own():
    """By the late start it had under 1 s and shared a cue with the next line, whose text then came up seconds early with it."""
    line = _segment(14.5, 15.3, "Oh, no.", heard=11.0)
    assert _cues(line, _segment(15.4, 16.3, "He's behind you.")) == [(11.0, 15.316), (15.4, 16.6)]


def test_a_short_line_of_a_real_answer_is_not_joined_either():
    """From an RTX 5080. The heard start gives it 1.04 s, and the next line is no longer 1.1 s early."""
    line = _segment(791.75, 792.55, "Excuse me.", heard=791.444)
    assert _cues(line, _segment(792.57, 793.49, "It is cold today.")) == [(791.444, 792.486), (792.57, 793.79)]


def test_a_line_without_that_room_is_joined_as_before():
    """It would be gone before it can be read, so it shares the next line's time, from the heard start on."""
    line, after = _segment(14.5, 15.3, "Oh, no.", heard=14.4), _segment(15.4, 16.3, "He's behind you.")
    assert _cues(line, after) == [(14.4, 16.6)]


def test_the_line_before_can_take_that_room():
    """Heard long before, but the line before is still up then."""
    line, after = _segment(14.5, 15.3, "Oh, no.", heard=11.0), _segment(15.4, 16.3, "He's behind you.")
    assert _cues(_segment(13.0, 14.3, "What's up with you?"), line, after) == [(13.0, 14.3), (14.384, 16.6)]


def test_a_next_line_written_at_the_same_time_leaves_no_overlap():
    """Both segments begin when the first one's words are over. It starts where it was heard, so it can end before the next one."""
    assert _cues(_segment(11.4, 11.4, "Come home.", heard=10.0), _segment(11.45, 13.0, "The boat is gone."))[0] == (10.0, 11.366)
