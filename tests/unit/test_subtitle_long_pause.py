"""A segment with a long pause in it: the pause gets a break, and the words on either side stay together."""

import copy
from unittest import mock

import pytest

from modules.core import subtitle_layout


@pytest.fixture(autouse=True)
def _defaults():
    with mock.patch.multiple(
        "modules.core.config_subtitles",
        SUBTITLE_MIN_DURATION=1.0,
        SUBTITLE_MAX_CPS=20.0,
        SUBTITLE_MAX_DURATION=5.0,
        SUBTITLE_MIN_GAP=0.084,
        SUBTITLE_READABILITY=frozenset(),
    ):
        yield


def _segment(text, *, lasting=None, start=10.0, **fields):
    """Words of 0.3 s, one right after the other. ``[8]`` in the text is a pause of 8 s, ``lasting`` gives words their own length."""
    words, now = [], start
    for token in text.split():
        if token.startswith("["):
            now += float(token.strip("[]"))
            continue
        end = now + (lasting or {}).get(token, 0.3)
        words.append({"word": f" {token}", "start": round(now, 3), "end": round(end, 3)})
        now = end
    return {"start": start, "end": words[-1]["end"], "text": "".join(word["word"] for word in words).strip(), "words": words, **fields}


def _cues(*segments, lines=2):
    return subtitle_layout.lay_out(copy.deepcopy(list(segments)), max_line_width=42, max_lines=lines)


def _texts(*segments, lines=2):
    return [cue["text"].replace("\n", " ") for cue in _cues(*segments, lines=lines)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I'm [32] sorry, are you all right?", ["I'm", "sorry, are you all right?"]),
        ("We only wanted to say that we are [28] sorry.", ["We only wanted to say that we are", "sorry."]),
        ("We have to [14] get out of here [17] before it gets dark.", ["We have to", "get out of here", "before it gets dark."]),
        ("I read it once [20] and then [0.8] never again after that", ["I read it once", "and then", "never again after that"]),
    ],
)
def test_the_words_between_long_pauses_stay_together(text, expected):
    """The break is at the pause, and there's no other one."""
    assert _texts(_segment(text)) == expected


def test_a_word_that_lasts_far_too_long_leaves_the_others_together():
    """The pause can be inside a word's own time, with no gap between the words."""
    cues = _cues(_segment("Well, we should all go home before it gets dark", lasting={"Well,": 24.0}))
    assert [cue["text"] for cue in cues] == ["Well,", "we should all go home before it gets dark"]
    assert cues[1]["start"] == 34.0


def test_long_speech_without_a_long_pause_is_cut_as_before():
    """The words last 5.5 s. Shown from the segment's start on they would fit 5 s, but there's no pause to blame for the small piece."""
    timed = {**dict.fromkeys(["they", "came", "home", "with", "me,"], 0.8), "before": 0.75, "dinner": 0.75}
    segment = _segment("they came home with me, before dinner", lasting=timed)
    segment["start"] += 0.8
    assert _texts(segment) == ["they came home with me,", "before dinner"]


@pytest.mark.parametrize(
    ("last_words", "joined"),
    [
        ({"before": 0.75, "dinner": 0.75}, True),  # two words
        ({"before": 0.5, "dinner": 0.5, "time": 0.5}, False),  # three
        ({"before": 0.25, "dinner": 0.25, "time": 0.49}, True),  # three words in under a second
        ({"before": 0.25, "dinner": 0.25, "time": 0.5}, False),  # in a second
    ],
)
def test_only_a_small_piece_is_joined(last_words, joined):
    """One or two words, or words said in under SUBTITLE_MIN_DURATION. Two full neighbours stay as they were cut."""
    timed = {**dict.fromkeys(["We", "were", "there."], 0.25), **dict.fromkeys(["they", "came", "home", "with", "me,"], 0.5)}
    ending = " ".join(last_words)
    texts = _texts(_segment(f"We were there. [9] they came home with me, {ending}", lasting={**timed, **last_words}))
    assert texts == ["We were there.", *([f"they came home with me, {ending}"] if joined else ["they came home with me,", ending])]


def test_a_small_piece_is_joined_with_the_one_after_it_as_well():
    """The first of the two can be the small one."""
    slow = dict.fromkeys(["Oh", "anyway,", "they", "all", "came", "home", "with", "me"], 0.6)
    segment = _segment("We were there. [6] Oh anyway, they all came home with me", lasting=slow)
    assert _texts(segment) == ["We were there.", "Oh anyway, they all came home with me"]


@pytest.mark.parametrize("lines", [1, 2])
@pytest.mark.parametrize("start", [21.1, 21.4])
@pytest.mark.parametrize("text", ["", " "])
def test_an_empty_segment_that_ends_with_a_piece_loses_no_text(lines, start, text):
    """It has no words, and it stands between the two pieces with the very end the second one looks for."""
    timed = {**dict.fromkeys(["they", "came", "home", "with", "me,"], 0.5), "before": 0.75, "dinner": 0.75}
    paused = _segment("We were there. [9] they came home with me, before dinner", lasting=timed)
    texts = _texts(paused, {"start": start, "end": 22.4, "text": text}, lines=lines)
    assert " ".join(" ".join(texts).split()) == "We were there. they came home with me, before dinner"


def test_the_joins_run_from_left_to_right():
    """Both "anyway," and "that night" are small. The first join leaves no room in five seconds for the second."""
    slow = dict.fromkeys(["nobody", "ever", "me,", "about", "dinner", "that", "night"], 0.75)
    segment = _segment("We were there. [14] nobody ever told me, anyway, about the dinner that night", lasting=slow)
    assert _texts(segment) == ["We were there.", "nobody ever told me, anyway, about the dinner", "that night"]


def test_two_sentences_cut_apart_stay_apart():
    """A break at a sentence end is a good one."""
    text = "Do as I say. [11] Morning, Miss Daisy. Good morning to you all."
    assert _texts(_segment(text, lasting={"Miss": 0.9})) == ["Do as I say.", "Morning, Miss Daisy.", "Good morning to you all."]


@pytest.mark.parametrize("early", [0.0, 2.0])
def test_words_that_need_more_than_five_seconds_stay_apart(early):
    """The words after the pause last 6.1 s, also when the segment ends before its last word does."""
    segment = _segment("Well [12] come over here right now", lasting={"over": 2.6, "right": 2.6})
    segment["end"] -= early
    cues = _cues(segment)
    assert len(cues) > 2
    assert all(cue["end"] - cue["start"] <= 5.0 for cue in cues)
    assert all(set(cue) == {"start", "end", "text"} for cue in cues)


def test_words_that_need_more_than_two_lines_stay_apart():
    """The words after the pause are 100 characters long."""
    text = "Well [20] " + "wonderful " * 10
    cues = _cues(_segment(text, lasting={"wonderful": 0.2}))
    assert len(cues) > 2
    assert all(len(line) <= 42 for cue in cues for line in cue["text"].split("\n"))
    assert all(cue["text"].count("\n") < 2 for cue in cues)


def test_the_sung_notes_count_in_the_width():
    """The words after the pause fit two lines of 42 characters, but not two of 38 between notes."""
    text = "Well [20] " + "wonderful " * 7 + "day today"
    with mock.patch("modules.core.config_sung.SUNG_LINES_MARKS", True):
        spoken, sung = (_cues(_segment(text, sung=sung)) for sung in (False, True))
    assert [len(spoken), len(sung)] == [2, 3]


@pytest.mark.parametrize("sung", [True, False])
def test_a_piece_is_never_joined_with_another_segments_line(sung):
    """Two segments can overlap, and a cue of the other one then stands between the two pieces."""
    timed = {**dict.fromkeys(["they", "came", "home", "with", "me,"], 0.5), "before": 0.75, "dinner": 0.75}
    paused = _segment("We were there. [9] they came home with me, before dinner", lasting=timed)
    between = {"start": 21.1, "end": 22.3, "text": "Good night then.", "sung": sung}
    assert _texts(paused) == ["We were there.", "they came home with me, before dinner"]
    assert _texts(paused, between) == ["We were there.", "they came home with me,", "Good night then.", "before dinner"]


@pytest.mark.parametrize("lines", [1, 2])
def test_no_line_starts_later_than_it_would_cut_up(lines):
    """Joining takes cues away and moves none."""
    segments = [_segment("I'm [32] sorry, are you all right?"), _segment("No. [9] I said [7] we should go home now", start=60.0)]
    with mock.patch.object(subtitle_layout, "_as_one", return_value=None):
        cut_up = _cues(*segments, lines=lines)
    joined = _cues(*segments, lines=lines)
    assert len(joined) < len(cut_up)
    assert {cue["start"] for cue in joined} <= {cue["start"] for cue in cut_up}
