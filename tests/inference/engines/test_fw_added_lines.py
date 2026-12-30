"""fw_added_lines: the lines FW_EARLY_STOP_SEARCH added go around the lowercase repair."""

from dataclasses import dataclass, field, replace

import pytest

from modules.inference.engines import fw_added_lines
from modules.inference.engines.fw_added_lines import AddedTokens, ShownTokens


@dataclass
class _Line:
    """A faster-whisper segment."""

    start: float
    end: float
    text: str
    tokens: list = field(default_factory=list)
    words: list | None = None


@dataclass
class _Word:
    """One of its words."""

    start: float
    end: float
    word: str


def _added(start, end, text):
    return _Line(start, end, text, AddedTokens())


def _around(lines, repair=lambda result: result):
    found, info = fw_added_lines.around(repair, (iter(lines), "info"))
    assert info == "info"
    return [line.text for line in found]


def test_the_repair_never_sees_an_added_line():
    """Its lines come back in their places, the last ones at the end."""
    seen = []

    def repair(result):
        segments, info = result
        return (seen.append(line.text) or line for line in segments), info

    lines = [_Line(0, 2, "One."), _added(3, 5, "two"), _added(6, 8, "three"), _Line(30, 31, "Four."), _added(40, 41, "five")]
    assert _around(lines, repair) == ["One.", "two", "three", "Four.", "five"]
    assert seen == ["One.", "Four."]


def test_a_place_the_repair_wrote_itself_has_no_line_twice():
    """A lowercase run on both sides of the added lines was decoded again, with everything in between."""

    def repair(result):
        segments, info = result
        run = list(segments)
        return iter([_Line(run[0].start, 9, "One, two, three."), _Line(20, 31, "Four.")]), info

    lines = [_Line(0, 2, "one"), _added(3, 5, "two three"), _added(12, 14, "Only here."), _added(24, 26, "four"), _Line(30, 31, "four")]
    assert _around(lines, repair) == ["One, two, three.", "Only here.", "Four."]


@pytest.mark.parametrize(
    ("repaired", "left"),
    [
        ([_Line(3, 5, "Where are you"), _Line(5.6, 8, "going?")], ["Where are you", "going?"]),  # its middle lies between them
        ([_Line(3.5, 5, "Where are you"), _Line(5.2, 8, "going?")], ["Where are you", "going?"]),  # and here it begins before both
        ([_Line(4, 5, "Where?")], ["where are you going", "Where?"]),  # a short one doesn't stand for all of it
    ],
)
def test_a_place_the_repair_wrote_in_two_lines_has_no_words_twice(repaired, left):
    """Together they lie over half of the added line or more."""

    def repair(result):
        list(result[0])
        return iter([_Line(0, 2, "One."), *repaired, _Line(30, 31, "Four.")]), result[1]

    lines = [_Line(0, 2, "one"), _added(3, 8, "where are you going"), _Line(30, 31, "four")]
    assert _around(lines, repair) == ["One.", *left, "Four."]


def test_a_short_line_over_the_middle_doesnt_cost_the_added_one():
    """It says 0.6 s of 5 s."""

    def repair(result):
        list(result[0])
        return iter([_Line(0, 2, "One."), _Line(5.2, 5.8, "Where?"), _Line(30, 31, "Four.")]), result[1]

    lines = [_Line(0, 2, "one"), _added(3, 8, "where are you going"), _Line(30, 31, "four")]
    assert _around(lines, repair) == ["One.", "where are you going", "Where?", "Four."]


def _made_room():
    """Today's line of two words from 0 to 9 s, before it the way it's shown with a line added at 4 s, and what follows."""
    tokens = [1, 2]
    today = _Line(0, 9, "two words", tokens, [_Word(0, 1, "two"), _Word(1, 9, "words")])
    shown = _Line(0, 4, "two words", ShownTokens(tokens), [_Word(0, 1, "two"), _Word(1, 4, "words")])
    return [shown, today, _added(4, 8, "Added."), _Line(30, 31, "Next.")]


def _repaired_as(new):
    """A repair that reads everything, notes what it got, and gives ``new`` of the first line."""
    got = []

    def repair(result):
        got.extend(result[0])
        return iter([new(got[0]), *got[1:]]), result[1]

    return repair, got


@pytest.mark.parametrize("text", ["two words", "Two words."])
def test_the_repair_gets_todays_last_line_as_it_is(text):
    """It decodes and measures with the end the line has without the added ones. It's shown with the other, in the look it has then."""
    lines = _made_room()
    repair, got = _repaired_as(lambda line: replace(line, text=text))
    found, _info = fw_added_lines.around(repair, (iter(lines), None))
    first, *rest = list(found)
    assert got == [lines[1], lines[3]]
    assert (first.text, first.start, first.end, [word.end for word in first.words]) == (text, 0, 4, [1, 4])
    assert [line.text for line in rest] == ["Added.", "Next."]


def test_a_line_the_repair_wrote_anew_ends_before_the_added_one_too():
    """It has today's end, which reaches into it. One that takes the added line's place keeps it, as before."""
    new = _Line(0, 5, "Two new words.", [3], [_Word(0, 3, "Two"), _Word(4.5, 5, "words.")])
    found, _info = fw_added_lines.around(_repaired_as(lambda _line: new)[0], (iter(_made_room()), None))
    first, *rest = list(found)
    assert (first.end, [(word.start, word.end) for word in first.words]) == (4, [(0, 3), (4, 4)])
    assert [line.text for line in rest] == ["Added.", "Next."]
    assert _around(_made_room(), _repaired_as(lambda _line: replace(new, end=9, words=None))[0]) == ["Two new words.", "Next."]
    assert _around(_made_room()[:2], _repaired_as(lambda _line: new)[0]) == ["Two new words."]


def test_a_line_that_makes_room_is_shown_once_without_a_repair():
    """Read one by one, as a film's lines come."""
    found, _info = fw_added_lines.around(lambda result: result, (iter(_made_room()), None))
    assert [(line.text, line.end) for line in found] == [("two words", 4), ("Added.", 8), ("Next.", 31)]


@pytest.mark.parametrize(
    ("lines", "left"),
    [
        ([_Line(0, 1, "No."), _Line(1, 2, "No."), _added(3, 4, "No!")], ["No.", "No."]),
        (
            [_added(3, 4, "Yes."), _added(4, 5, "No."), _added(5, 6, "no"), _Line(30, 31, "No."), _Line(31, 32, "No.")],
            ["Yes.", "No.", "No."],
        ),
        ([_Line(0, 1, "No."), _added(3, 4, "Yes."), _added(5, 6, "No.")], ["No.", "Yes.", "No."]),
        ([_Line(0, 1, "..."), _added(3, 4, "?")], ["...", "?"]),
    ],
)
def test_three_equal_lines_never_cost_one_of_todays(lines, left):
    """The server keeps one of three equal lines in a row, so an added one never stands beside its like."""
    assert _around(lines) == left


def test_lines_come_as_they_are_read():
    """A caller that stops early has every line that was ready."""
    read = []
    source = (read.append(line) or line for line in [_Line(0, 1, "One."), _added(2, 3, "two"), _Line(30, 31, "Three.")])
    found, _info = fw_added_lines.around(lambda result: result, (source, None))
    assert next(found).text == "One." and len(read) == 1


def test_lines_dont_wait_for_the_added_ones_further_on():
    """The repair keeps one line back, so the next window's added lines are read before that window's line comes."""
    read = []

    def film():
        for window in range(6):
            for line in (
                _Line(window * 30, window * 30 + 2, f"Line {window}."),
                _added(window * 30 + 5, window * 30 + 12, f"added {window}"),
            ):
                read.append(window)
                yield line

    def one_back(result):
        def go():
            kept = None
            for line in result[0]:
                if kept:
                    yield kept
                kept = line
            yield kept

        return go(), result[1]

    found, _info = fw_added_lines.around(one_back, (film(), None))
    assert next(found).text == "Line 0." and read[-1] <= 2
    assert [line.text for line in found][-2:] == ["Line 5.", "added 5"]


def _spoken(*words, tokens=()):
    """A line of ``(word, start, end)``."""
    said = [_Word(start, end, word) for word, start, end in words]
    return _Line(said[0].start, said[-1].end, "".join(word.word for word in said), tokens, said)


def _times(line):
    return [(word.start, word.end) for word in line.words]


@pytest.mark.parametrize(
    ("words", "times"),
    [
        ([(" Bring", 10.0, 10.5), (" the", 80.0, 80.2), (" lamp.", 80.2, 80.8)], [(79.5, 80.0), (80.0, 80.2), (80.2, 80.8)]),
        ([(" No.", 10, 10.5), (" We", 10.5, 11), (" can", 14, 14.5)], [(10, 10.5), (13.5, 14), (14, 14.5)]),  # a sentence inside the line
        ([(" I'm", 10, 13), (" here.", 15.5, 16)], [(13, 15.5), (15.5, 16)]),  # a long word: no further back than its own end
    ],
)
def test_a_word_before_a_cut_goes_to_the_one_it_was_heard_with(words, times):
    """Only times change, and the line starts at its first word."""
    line = _spoken(*words, tokens=AddedTokens())
    found, _ = fw_added_lines.around(lambda result: result, (iter([line]), "info"))
    (moved,) = found
    assert _times(moved) == times
    assert (moved.start, moved.end, moved.text) == (times[0][0], line.end, line.text)
    assert _times(line) == [(start, end) for _, start, end in words]  # the library's own line isn't touched


@pytest.mark.parametrize(
    "words",
    [
        [(" Bring", 10.0, 10.5), (" the", 12.5, 13.0)],  # a pause of 2 s
        [(" Marta,", 10.0, 10.5), (" listen.", 80.0, 80.5)],  # said before the pause
        [(" bring", 10.0, 10.5), (" the", 80.0, 80.5)],  # lowercase text has no marks, so a missing one says nothing
        [(" Bring", 10.0, 10.5), (" the", 10.5, 11.0), (" lamp.", 80.0, 80.5)],  # not the word that starts the sentence
        [(" Ask", 10.0, 10.5), (" Marta", 10.5, 11.0), (" again.", 80.0, 80.5)],  # a capital, but the sentence began before it
        [(" Mr.", 10.0, 10.5), (" Smith", 10.5, 11.0), (" left.", 80.0, 80.5)],  # the point after a title ends no sentence
        [(" Bring.", 10.0, 10.5)],
    ],
)
def test_other_words_stay_where_they_are(words):
    """Nothing tells that they belong behind the pause."""
    line = _spoken(*words, tokens=AddedTokens())
    found, _ = fw_added_lines.around(lambda result: result, (iter([line]), "info"))
    assert list(found) == [line]


@pytest.mark.parametrize("later", [3.0, 80.0])
def test_a_line_whose_first_word_stays_keeps_its_start(later):
    """Without the VAD a word can begin before its line. The line before would be cut for it. Whether a later word moves or not."""
    said = _spoken((" No.", 2.5, 2.9), (" We", 2.9, 3.0), (" can", later, later + 0.5), tokens=AddedTokens())
    line = replace(said, start=3.0)
    found, _ = fw_added_lines.around(lambda result: result, (iter([line]), "info"))
    (kept,) = found
    assert (kept.start, kept.words[0].start, kept.words[1].end) == (3.0, 2.5, later)


def test_todays_lines_keep_their_words_before_a_cut():
    """The layout sees to those, with what the speech detector heard."""
    line = _spoken((" Bring", 10.0, 10.5), (" the", 80.0, 80.5), tokens=[1])
    found, _ = fw_added_lines.around(lambda result: result, (iter([line]), "info"))
    assert next(iter(found)) is line
