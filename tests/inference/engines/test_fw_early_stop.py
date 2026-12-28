"""A window that FASTER-WHISPER closed early is searched once more, and the longer answer is taken only when it's better."""

import dataclasses
import importlib
import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import faster_whisper_engine, fw_early_stop

BEGIN = 1000
SHORT = [BEGIN, 7, 8, BEGIN + 100]  # one line, closed at 2 s
LONG = [BEGIN, 7, 8, BEGIN + 100, BEGIN + 100, 9, 10, BEGIN + 400, BEGIN + 400, 11, BEGIN + 1200]


@dataclasses.dataclass
class _Options:
    """The library's options that count here, with the server's values."""

    beam_size: int = 5
    patience: float = 1.0
    temperatures: tuple = (0.0, 0.2, 0.4)
    log_prob_threshold: float | None = -1.0
    compression_ratio_threshold: float | None = 2.4
    no_speech_threshold: float | None = 0.6


def _answer(tokens, score=-0.5, temperature=0.0, ratio=1.0, no_speech=0.0):
    result = SimpleNamespace(sequences_ids=[tokens], scores=[score], no_speech_prob=no_speech)
    return result, score, temperature, ratio


class _Library:
    """faster-whisper's part of this: it pads a window to 30 s with zeros, and more patience can find another answer."""

    time_precision = 0.02
    first = _answer(SHORT)
    second = _answer(LONG, -0.2)

    def __init__(self, *_args, **_kwargs):
        self.model = SimpleNamespace(device="cpu")
        self.asked = []

    def encode(self, features):
        """The encoder's output, which nobody looks into."""
        return "encoded", features.shape

    def add_word_timestamps(self):
        """Not asked here. fw_last_frame wants it to be there."""

    def generate_with_fallback(self, encoder_output, _prompt, _tokenizer, options):
        """Today's answer, or the second one."""
        self.asked.append((encoder_output, options))
        answer = self.first if len(self.asked) == 1 else self.second
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(name="window")
def fixture_window(monkeypatch, tmp_path):
    """Decode one window of so many frames with the library's stand-in, as an engine that loaded it gets it."""
    monkeypatch.setattr(config_intel, "FW_EARLY_STOP_SEARCH", True)
    monkeypatch.setattr(faster_whisper_engine, "_ensure_ct2_weights", str)

    def decode(first=None, second=None, frames=3000, options=None, encode=True):
        answers = {"first": first or _Library.first, "second": second or _Library.second}
        monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=type("WhisperModel", (_Library,), answers)))
        library = [faster_whisper_engine.FasterWhisperEngine(str(tmp_path), device="cpu") for _ in range(2)][-1].model
        features = np.zeros((80, 3000), dtype=np.float32)
        features[:, :frames] = -0.5
        encoded = library.encode(features) if encode else "encoded elsewhere"
        got = library.generate_with_fallback(encoded, ["prompt"], SimpleNamespace(timestamp_begin=BEGIN), options or _Options())
        return got[0].sequences_ids[0], library.asked

    fw_early_stop.forget_window()
    return decode


def test_a_longer_and_better_answer_is_taken(window, caplog):
    """The scene behind the first line comes back, from the same encoder output, at temperature 0 and with more patience."""
    caplog.set_level(logging.INFO)
    tokens, asked = window()
    assert tokens == LONG and len(asked) == 2
    assert asked[0][0] == asked[1][0]
    assert asked[1][1] == dataclasses.replace(_Options(), patience=8.0, temperatures=[0.0])
    assert "closed 28.0 s early" in caplog.text


def test_the_switch_is_off_when_nobody_sets_it(monkeypatch):
    """Empty is what the Compose file hands on when it isn't set."""
    for value, wanted in ((None, False), ("", False), ("false", False), ("true", True)):
        with monkeypatch.context() as patch:
            patch.delenv("FW_EARLY_STOP_SEARCH", raising=False)
            if value is not None:
                patch.setenv("FW_EARLY_STOP_SEARCH", value)
            assert importlib.reload(config_intel).FW_EARLY_STOP_SEARCH is wanted
    importlib.reload(config_intel)


def test_nothing_is_searched_twice_without_the_switch(monkeypatch, window):
    """Today's answer stays."""
    monkeypatch.setattr(config_intel, "FW_EARLY_STOP_SEARCH", False)
    tokens, asked = window()
    assert tokens == SHORT and len(asked) == 1


@pytest.mark.parametrize(
    "tokens",
    [
        [BEGIN, 7, BEGIN + 1101],  # 7.98 s left
        LONG[:-1],  # the last line isn't closed, so the library goes on from it
        [*LONG[:4], BEGIN + 100],  # a pair at the end, the library goes on from there as well
        [BEGIN + 100],
        [],
    ],
)
def test_other_endings_are_left_alone(window, tokens):
    """Only a single closing stamp makes the library jump over the rest."""
    got, asked = window(first=_answer(tokens))
    assert got == tokens and len(asked) == 1


def test_the_end_of_the_sound_is_no_early_stop(window):
    """A last window of 9 s that closes at 2 s has 7 s left, and what follows is only the library's padding."""
    assert len(window(frames=900)[1]) == 1
    assert len(window(frames=1000)[1]) == 2


def test_a_window_of_unknown_length_is_left_alone(window):
    """Without the features there's no telling where the sound ends."""
    assert len(window(encode=False)[1]) == 1


def test_a_window_the_library_drops_as_silence_is_left_alone(window):
    """Its text never gets into the subtitle."""
    assert len(window(first=_answer(SHORT, -1.2, no_speech=0.9))[1]) == 1
    assert len(window(first=_answer(SHORT, -0.5, no_speech=0.9))[1]) == 2


@pytest.mark.parametrize("options", [_Options(beam_size=1), _Options(patience=8.0)])
def test_nothing_to_gain_from_more_patience(window, options):
    """One candidate has no patience, and a caller who asked for as much had it already."""
    assert len(window(options=options)[1]) == 1


@pytest.mark.parametrize(
    "second",
    [
        _answer(LONG, -0.5),  # not better
        _answer(LONG, -0.2, ratio=3.0),  # the library itself would call it a loop
        _answer(SHORT, -0.2),
        _answer([BEGIN, 7, 8, BEGIN + 100, BEGIN + 1490], -0.2),  # a stray stamp, no words
        _answer([BEGIN, 7, 8, 9, BEGIN + 1490], -0.2),  # the same line, only stretched
        _answer([*SHORT, BEGIN + 100, 9, BEGIN + 240], -0.2),  # 2.8 s more
        _answer([], -0.1),
    ],
)
def test_no_better_answer(window, second):
    """Today's line stays as it is."""
    tokens, asked = window(second=second)
    assert tokens == SHORT and len(asked) == 2


@pytest.mark.parametrize(
    ("starts", "ends", "taken"),
    [
        (1.8, 9.0, True),  # the second answer puts the same stamp 0.2 s earlier
        (1.6, 9.0, False),  # 0.4 s: the line began before the old stamp, so it isn't a new one
        (2.0, 5.0, True),  # 3 s further
        (2.0, 4.98, False),
    ],
)
def test_where_the_new_line_has_to_lie(window, starts, ends, taken):
    """It begins at the old stamp, 2 s, with 0.3 s of room, and ends 3 s behind it."""
    second = [BEGIN, 7, BEGIN + round(starts / 0.02), BEGIN + round(starts / 0.02), 9, BEGIN + round(ends / 0.02)]
    assert (window(second=_answer(second, -0.2))[0] == second) is taken


def test_a_last_line_without_a_stamp_reaches_the_end(window):
    """The library then goes on from the last closed line, so nothing behind it is lost."""
    unclosed = [*SHORT, BEGIN + 100, 9, 10]
    assert window(second=_answer(unclosed, -0.2))[0] == unclosed


def test_after_a_higher_temperature_the_scores_are_not_compared(window):
    """No answer passed the library's tests at temperature 0. One that does would have been taken at once."""
    guessed = _answer(SHORT, -0.1, temperature=0.4)
    assert window(first=guessed)[0] == LONG
    assert window(first=guessed, second=_answer(LONG, -1.1))[0] == SHORT


def test_without_the_librarys_limits_only_the_score_counts(window):
    """A caller can turn both off."""
    free = _Options(log_prob_threshold=None, compression_ratio_threshold=None, no_speech_threshold=None)
    assert window(_answer(SHORT, -3.0), _answer(LONG, -2.0, ratio=9.0), options=free)[0] == LONG


@pytest.mark.parametrize("fault", [RuntimeError("no room"), MemoryError("no room"), IndexError("no room")])
def test_a_fault_in_the_second_search_keeps_the_first_answer(window, caplog, fault):
    """A repair never costs the film."""
    tokens, _asked = window(second=fault)
    assert tokens == SHORT and "no room" in caplog.text


def test_an_answer_that_cant_be_judged_keeps_the_first_one(window, caplog):
    """A library that gives no score back is a fault of the second search too."""
    unscored = _answer(LONG)
    unscored[0].scores = []
    assert window(second=unscored)[0] == SHORT and "IndexError" in caplog.text


def test_a_library_without_these_methods_still_loads(caplog):
    """An update may move them. The switch then does nothing, and says so."""
    fw_early_stop.listen_on(type("WhisperModel", (), {}))
    assert "FW_EARLY_STOP_SEARCH does nothing" in caplog.text
