"""A segment's first word starts with the voice, not in the pause before it that faster-whisper gave it."""

import dataclasses
import types
from unittest import mock

import pytest

from modules.inference.engines import engine_factory, fw_first_word


@dataclasses.dataclass
class _Word:
    start: float
    end: float
    word: str


@dataclasses.dataclass
class _Segment:
    start: float
    end: float
    words: list | None


@pytest.mark.parametrize(
    ("text", "start"),
    [
        (" In", 10.22),
        (" Let,", 10.18),
        (" Élan", 10.14),
        (" Unfortunately,", 10.0),  # long enough to need its half second
        (" 15", 10.0),
        (" FBI", 10.0),
        (" I", 10.26),
        ("今日", 10.0),
    ],
)
def test_a_first_word_is_no_longer_than_its_letters_need(text, start):
    """Only its start moves, and the segment's with it. Numbers, initials and scripts without an alphabet stay."""
    segment = _Segment(10.0, 11.4, [_Word(10.0, 10.5, text), _Word(10.5, 11.4, " about")])
    [out] = fw_first_word.shortened(([segment], None))[0]
    assert (round(out.start, 2), round(out.words[0].start, 2)) == (start, start)
    assert (out.end, out.words[0].end, out.words[1]) == (11.4, 10.5, _Word(10.5, 11.4, " about"))


def test_a_segment_without_words_is_passed_on():
    """There is no word to go by, so the decoder's times stay."""
    segment = _Segment(1.0, 2.0, None)
    assert list(fw_first_word.shortened(([segment], None))[0]) == [segment]


def test_the_engine_shortens_first_words_before_it_adds_the_lead():
    """S01E05 6:18: "In about sixty seconds." after a pause, with large-v3's 0.15 s added to the shortened word."""
    segment = _Segment(1.0, 1.9, [_Word(1.0, 1.5, " In"), _Word(1.5, 1.9, " about")])
    model = mock.Mock()
    model.transcribe.return_value = (iter([segment]), types.SimpleNamespace(duration=10.0))
    fake = types.SimpleNamespace(WhisperModel=mock.Mock(return_value=model))
    with mock.patch.dict("sys.modules", {"faster_whisper": fake}):
        engine = engine_factory.FasterWhisperEngine("Systran/faster-whisper-large-v3", device="cpu")
    [found] = engine.transcribe("/tmp/a.wav", language="en", word_timestamps=True)[0]
    assert [round(time, 2) for time in (found.start, found.words[0].start, found.words[0].end, found.end)] == [1.37, 1.37, 1.65, 2.05]
