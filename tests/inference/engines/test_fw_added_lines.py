"""fw_added_lines: the lines FW_EARLY_STOP_SEARCH added go around the lowercase repair."""

from dataclasses import dataclass, field

import pytest

from modules.core import config_intel
from modules.inference.engines import fw_added_lines
from modules.inference.engines.fw_added_lines import AddedTokens


@dataclass
class _Line:
    """A faster-whisper segment."""

    start: float
    end: float
    text: str
    tokens: list = field(default_factory=list)


@pytest.fixture(name="_switch", autouse=True)
def fixture_switch(monkeypatch):
    """On, as it has to be for a line to be added."""
    monkeypatch.setattr(config_intel, "FW_EARLY_STOP_SEARCH", True)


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


def test_with_the_switch_off_the_repair_gets_the_answer_itself(monkeypatch):
    """Whatever kind it is."""
    monkeypatch.setattr(config_intel, "FW_EARLY_STOP_SEARCH", False)
    assert fw_added_lines.around(lambda result: result, "the library's answer") == "the library's answer"
