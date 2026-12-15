"""fw_flat_redecode: FASTER-WHISPER's lowercase streams decoded again, segments streamed one at a time."""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional

import pytest

from modules.core import config_intel
from modules.inference.engines import fw_flat_redecode as fw


@dataclass
class Word:
    start: float
    end: float
    word: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: Optional[List[Word]] = field(default=None)


STREAM = [
    Segment(0.0, 2.0, "Scandinavian cemetery."),
    Segment(2.0, 5.0, "only dead men keep secrets"),
    Segment(5.0, 8.0, "you taught me that son"),
    Segment(8.0, 11.0, "fury why have you called"),
    Segment(11.0, 12.0, "Why?"),
]
GOOD = [
    Segment(0.0, 2.0, "Scandinavian cemetery."),
    Segment(2.0, 4.0, "Only dead men keep secrets."),
    Segment(4.0, 6.0, "You taught me that, son."),
    Segment(6.0, 9.0, "Fury, why have you called?"),
]


def _redecoder(result, calls):
    def redecode(start, end):
        calls.append((start, end))
        return result

    return redecode


def test_an_accepted_redecode_replaces_the_stream_and_keeps_the_rest():
    calls = []
    out = list(fw.repaired(iter(STREAM), _redecoder(GOOD, calls)))
    assert [s.text for s in out] == [s.text for s in GOOD] + ["Why?"]
    assert calls == [(0.0, 11.0)]


@pytest.mark.parametrize(
    "new",
    [
        [Segment(0.0, 11.0, "only dead men keep secrets you taught me that son fury why have you called")],
        [Segment(0.0, 11.0, "Only dead men keep secrets. You taught me that, son. Fury, why have you called? And then a whole lot more.")],
        [],
    ],
    ids=["still-lowercase", "more-than-20-percent-added", "nothing"],
)
def test_a_worse_redecode_keeps_the_original(new):
    out = list(fw.repaired(iter(STREAM), _redecoder(new, [])))
    assert out == STREAM


def test_a_failed_redecode_keeps_the_original():
    def broken(_start, _end):
        raise RuntimeError("model gone")

    assert list(fw.repaired(iter(STREAM), broken)) == STREAM


def test_two_lowercase_segments_are_not_a_stream():
    calls = []
    short = STREAM[:3] + STREAM[4:]
    assert list(fw.repaired(iter(short), _redecoder(GOOD, calls))) == short
    assert not calls


def test_segments_stream_with_at_most_one_held_back():
    """A caller that stops early (a paused decode) got every segment it was handed, one segment late at most."""
    plain = [Segment(float(k), k + 1.0, f"Line {k}.") for k in range(5)]
    seen = []

    def source():
        for segment in plain:
            seen.append(segment)
            yield segment

    out = fw.repaired(source(), _redecoder(GOOD, []))
    assert next(out) is plain[0] and len(seen) == 2


def test_times_and_words_are_moved_by_the_clip_start():
    moved = fw._shifted(Segment(1.0, 2.0, "Hi.", [Word(1.0, 1.5, " Hi.")]), 20.0)
    assert (moved.start, moved.end, moved.words[0].start, moved.words[0].end) == (21.0, 22.0, 21.0, 21.5)


def test_wrap_needs_the_switch_a_language_and_a_path(monkeypatch):
    result = (iter(STREAM), SimpleNamespace(language="en"))
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", False)
    assert fw.wrap(None, "/a.wav", result, {"language": "en"}) is result
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", True)
    assert fw.wrap(None, "/a.wav", result, {"language": None}) is result
    assert fw.wrap(None, object(), result, {"language": "en"}) is result
    assert fw.wrap(None, "/a.wav", result, {"language": "en"}) is not result
