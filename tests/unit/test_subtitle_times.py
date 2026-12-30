"""How long a cue stays up (modules/core/subtitle_times.py): the tail after the last word, and the stop at new speech."""

from unittest import mock

import pytest

from modules.core import config_subtitles, subtitle_layout, subtitles

_ALL = frozenset({"pauses", "hold", "fragments"})


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """The shipped limits, with every rule on."""
    limits = {"MIN_DURATION": 1.0, "MAX_CPS": 20.0, "MAX_DURATION": 5.0, "MIN_GAP": 0.084, "READABILITY": _ALL}
    for name, value in limits.items():
        monkeypatch.setattr(config_subtitles, f"SUBTITLE_{name}", value)


def _segment(start, end, text, last_word_end=None):
    """A segment with word times when ``last_word_end`` is given: the words share the time up to it evenly."""
    segment = {"start": start, "end": end, "text": text}
    if last_word_end is not None:
        words = text.split()
        each = (last_word_end - start) / len(words)
        segment["words"] = [{"word": f" {w}", "start": start + i * each, "end": start + (i + 1) * each} for i, w in enumerate(words)]
    return segment


def _lay_out(segments, speech_starts=()):
    return subtitle_layout.lay_out(segments, max_line_width=42, max_lines=2, speech_starts=speech_starts)


def _end(segments, speech_starts=()):
    """The first cue's end."""
    return _lay_out(segments, speech_starts)[0]["end"]


LINE = "Meet me at the old station."


@pytest.mark.parametrize(
    ("end", "last_word_end", "expected"),
    [(2.0, 2.0, 2.3), (2.0, 2.1, 2.4), (2.2, 2.0, 2.3), (2.6, 2.0, 2.6), (2.0, None, 2.3), (4.9, 4.9, 5.0)],
    ids=["word and segment", "word ends later", "segment ends later", "segment long enough", "no word times", "five seconds"],
)
def test_a_cue_stays_up_a_little_after_its_last_word(end, last_word_end, expected):
    """0.3 s from the last word's end, or from the segment's without word times, and never over the longest time."""
    cue = _lay_out([_segment(0.0, end, LINE, last_word_end)])[0]
    assert cue["end"] == pytest.approx(expected)
    assert "last_word_end" not in cue


@pytest.mark.parametrize(
    ("rules", "expected", "stopped"),
    [({"hold"}, 2.3, 2.116), ({"pauses", "fragments"}, 2.0, 2.0), (set(), 2.0, 2.0)],
    ids=["hold", "the others", "off"],
)
def test_the_tail_is_part_of_hold(monkeypatch, rules, expected, stopped):
    """Without ``hold`` a cue ends as it did, whatever the detector heard."""
    monkeypatch.setattr(config_subtitles, "SUBTITLE_READABILITY", frozenset(rules))
    assert _end([_segment(0.0, 2.0, LINE, 2.0)]) == pytest.approx(expected)
    assert _end([_segment(0.0, 2.0, LINE, 2.0)], [2.2]) == pytest.approx(stopped)


def test_the_tail_keeps_the_gap_and_moves_no_start():
    """The next cue starts when it did, 84 ms after the first one goes."""
    cues = _lay_out([_segment(0.0, 2.0, LINE, 2.0), _segment(2.2, 4.0, "I will be there.", 4.0)])
    assert [cue["start"] for cue in cues] == [0.0, 2.2]
    assert cues[0]["end"] == pytest.approx(2.116)


def test_a_split_segments_cues_each_get_their_tail():
    """The first cue counts from its own last word, the last one from the segment's."""
    words = [("This", 0.0, 0.3), ("one", 0.3, 0.6), ("ends", 0.6, 0.9), ("here.", 0.9, 2.0), ("That", 6.0, 6.3), ("one", 6.3, 6.6)]
    words += [("ends", 6.6, 7.0), ("later.", 7.0, 8.0)]
    text = " ".join(word for word, _, _ in words)
    segment = {"start": 0.0, "end": 7.9, "text": text, "words": [{"word": w, "start": a, "end": b} for w, a, b in words]}
    cues = _lay_out([segment])
    assert [(cue["start"], cue["end"]) for cue in cues] == [(0.0, 2.3), (6.0, 8.3)]


def test_a_joined_cue_counts_from_the_second_ones_last_word():
    """Two short lines shown as one stay up 0.3 s after the last word of both."""
    cues = _lay_out([_segment(0.0, 0.5, "Hey.", 0.5), _segment(0.6, 2.0, "What up?", 1.9)])
    assert cues == [{"start": 0.0, "end": pytest.approx(2.2), "text": "Hey.\nWhat up?"}]


@pytest.mark.parametrize(
    ("segments", "speech", "held", "stopped"),
    [
        (
            [_segment(85.843, 86.5, "Good one.", 86.5), _segment(87.304, 89.159, "I love what you've made of the salad.")],
            86.88,
            87.22,
            86.843,
        ),
        (
            [_segment(2620.353, 2621.429, "Don't want any soup."), _segment(2621.914, 2622.9, "I cook each day.")],
            2621.568,
            2621.83,
            2621.484,
        ),
        ([_segment(0.0, 0.6, "Hi.", 0.6), _segment(9.0, 10.0, LINE)], 1.15, 1.2, 1.066),
        ([_segment(0.0, 2.0, LINE, 2.0), _segment(9.0, 10.0, LINE)], 2.05, 2.3, 2.0),
        ([_segment(0.0, 2.0, LINE, 2.0), _segment(9.0, 10.0, LINE)], 1.4, 2.3, 2.3),
        ([_segment(0.0, 2.0, LINE, 2.0), _segment(9.0, 10.0, LINE)], 3.0, 2.3, 2.3),
    ],
    ids=["from an episode", "from a film", "hold", "closer than the gap", "inside the line", "after the tail"],
)
def test_what_the_rules_add_stops_before_new_speech(segments, speech, held, stopped):
    """The tail, the hold and the closed pause end 84 ms before somebody speaks, and the line's own time stays."""
    assert _end(segments) == pytest.approx(held)
    assert _end(segments, [0.5, speech, speech + 0.4]) == pytest.approx(stopped)


def test_the_shipped_minimum_and_reading_speed_stay_in_new_speech():
    """Only what the rules add is cut: a line keeps its second, and the time to read it."""
    assert _end([_segment(0.0, 0.3, "Hi.", 0.3)], [0.5]) == pytest.approx(1.0)
    text = "This line has sixty characters and it says so in the test"
    assert _end([_segment(0.0, 1.5, text, 1.5)], [1.7]) == pytest.approx(len(text) / 20.0)


def test_the_writers_pass_the_speech_on():
    """SRT and VTT for the server's own layout stop at new speech. A request's own width takes no notice of it."""
    result = {"segments": [_segment(1.0, 3.0, LINE, 3.0)]}
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        assert "00:00:03,200" in subtitles.generate_srt(result, default_layout=True, speech_starts=[3.284])
        assert "00:00:03.200" in subtitles.generate_vtt(result, default_layout=True, speech_starts=[3.284])
        assert "00:00:03,000" in subtitles.generate_srt(result, max_line_width=60, default_layout=True, speech_starts=[3.284])
