"""A window that FASTER-WHISPER closed early is searched once more, and the longer answer is taken only when it's better."""

import dataclasses
import logging
import multiprocessing
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import faster_whisper_engine, fw_early_stop, worker_runtime
from modules.inference.engines.fw_added_lines import AddedTokens, ShownTokens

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
    word_timestamps: bool = True
    condition_on_previous_text: bool = False
    hallucination_silence_threshold: float | None = None


def _tokenizer():
    """The library makes a new one for each call."""
    return SimpleNamespace(timestamp_begin=BEGIN, decode=lambda tokens: " ".join(f"Word{token}" for token in tokens))


def _answer(tokens, score=-0.5, temperature=0.0, ratio=1.0, no_speech=0.0):
    result = SimpleNamespace(sequences_ids=[tokens], scores=[score], no_speech_prob=no_speech)
    return result, score, temperature, ratio


class _Library:
    """faster-whisper's part of this: it pads a window to 30 s with zeros, and more patience can find another answer."""

    time_precision = 0.02
    sure = 0.9
    first = _answer(SHORT)
    second = _answer(LONG, -0.2)

    def __init__(self, *_args, **_kwargs):
        self.model = SimpleNamespace(device="cpu")
        self.asked, self.timed = [], []

    def encode(self, features):
        """The encoder's output, which nobody looks into."""
        return "encoded", features.shape

    def add_word_timestamps(self, segments, _tokenizer, _encoder_output, num_frames, last_speech_timestamp=0.0):
        """As the library: it writes the words into the lines. Each word's time here depends on all lines timed together."""
        self.timed.append(last_speech_timestamp)
        together = sum(len(line["tokens"]) for line in segments[0])
        for line in segments[0]:
            word = {"start": line["start"], "end": line["end"] + together / 100, "probability": self.sure}
            line["words"] = [word] if line["tokens"][1:-1] else []
            line["end"] = line["end"] + num_frames / 1000
        return "the end"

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
        decode.library, decode.tokenizer = library, _tokenizer()
        got = library.generate_with_fallback(encoded, ["prompt"], decode.tokenizer, options or _Options())
        decode.answer = got
        return got[0].sequences_ids[0], library.asked

    monkeypatch.setattr(fw_early_stop, "_WINDOW", threading.local())
    return decode


def test_a_longer_and_better_answer_is_taken(window, caplog):
    """The scene behind the first line comes back, from the same encoder output, at temperature 0 and with more patience."""
    caplog.set_level(logging.INFO)
    tokens, asked = window()
    assert "searched again" not in caplog.text  # that's told once the words have their times
    _time(window.library, window.tokenizer, _lines(tokens))
    assert tokens == LONG and len(asked) == 2
    assert asked[0][0] == asked[1][0]
    assert asked[1][1] == dataclasses.replace(_Options(), patience=8.0, temperatures=[0.0])
    assert "closed 28.0 s early was searched again: taken" in caplog.text


def test_todays_line_stays_as_it_is_and_only_what_follows_is_added(window):
    """The second answer has other words up to the stamp. They stay out, and so does the line that begins before it and the one
    the window's end cuts off."""
    second = [BEGIN, 5, 6, BEGIN + 60, BEGIN + 60, 7, BEGIN + 200, BEGIN + 200, 9, BEGIN + 400, BEGIN + 400, 11, 12]
    tokens, _asked = window(second=_answer(second, -0.2))
    assert tokens == [*SHORT, BEGIN + 200, 9, BEGIN + 400]
    first = _Library.first
    assert (window.answer[0].scores, window.answer[0].no_speech_prob, *window.answer[1:]) == (first[0].scores, 0.0, *first[1:])


def test_the_joined_answer_ends_on_a_single_stamp(window):
    """That's how the library knows that the next window begins behind this one, as it did without the added lines."""
    tokens, _asked = window()
    assert tokens[-2] < BEGIN <= tokens[-1]


def test_an_added_line_never_begins_before_the_old_stamp(window):
    """The second answer put the same stamp 0.2 s earlier."""
    assert window(second=_answer([BEGIN, 7, BEGIN + 90, BEGIN + 90, 9, BEGIN + 450], -0.2))[0] == [*SHORT, BEGIN + 100, 9, BEGIN + 450]
    blink = [BEGIN, 7, BEGIN + 90, BEGIN + 90, 5, BEGIN + 98, BEGIN + 98, 9, BEGIN + 450]  # a line that lies before it altogether
    assert window(second=_answer(blink, -0.2))[0] == [*SHORT, BEGIN + 100, 9, BEGIN + 450]


@pytest.mark.parametrize(
    ("said", "added"),
    [
        ([7, 8, 6], []),  # all of today's line
        ([8, 6, 5], [8, 6, 5]),
        ([7, 8], [7, 8]),  # "No, no." is often said twice
    ],
)
def test_a_line_that_repeats_todays_last_one_stays_out(window, said, added):
    """The second answer can put today's words behind the stamp. What follows them is still added."""
    today, rest = [BEGIN, 7, 8, 6, BEGIN + 100], [BEGIN + 300, 9, BEGIN + 500]
    second = [BEGIN, 3, BEGIN + 100, BEGIN + 100, *said, BEGIN + 300, *rest]
    line = [BEGIN + 100, *added, BEGIN + 300] if added else []
    assert window(first=_answer(today), second=_answer(second, -0.2))[0] == [*today, *line, *rest]
    alone = _answer([BEGIN, 3, BEGIN + 100, BEGIN + 100, *said, BEGIN + 300], -0.2)
    assert len(window(first=_answer(today), second=alone)[0]) == len(today) + len(line)


def test_an_answer_without_a_whole_line_gets_the_others_behind_it(window, caplog):
    """The library makes a line of it although no stamp opens it. There's nothing to repeat then, and that's no fault."""
    odd = [7, 8, BEGIN + 100]
    assert window(first=_answer(odd))[0] == [BEGIN, *odd, *LONG[4:]]
    assert "failed" not in caplog.text


def test_a_single_line_still_begins_with_the_window(window):
    """Without other lines the library begins it there, whatever its stamp says."""
    assert window(first=_answer([BEGIN + 40, 7, BEGIN + 100]))[0][:3] == [BEGIN, 7, BEGIN + 100]
    two = [BEGIN + 40, 7, BEGIN + 60, BEGIN + 60, 8, BEGIN + 100]
    assert window(first=_answer(two))[0][: len(two)] == two


def _lines(tokens):
    """The lines the library makes of an answer that ends on a single stamp."""
    pairs = [i for i in range(1, len(tokens)) if min(tokens[i - 1], tokens[i]) >= BEGIN]
    cuts = [tokens[a:b] for a, b in zip([0, *pairs], [*pairs, len(tokens)])]
    return [{"start": (cut[0] - BEGIN) / 50, "end": (cut[-1] - BEGIN) / 50, "tokens": cut} for cut in cuts]


def _time(library, tokenizer, lines, last_end=0.5):
    library.add_word_timestamps([lines], tokenizer, "encoded", 3000, last_speech_timestamp=last_end)
    return lines


def test_todays_words_and_the_next_window_get_todays_times(window):
    """Today's line is timed by itself. The next window is told where the last word ended without the added lines."""
    today = _time(_Library(), _tokenizer(), _lines(SHORT))
    tokens, _asked = window()
    lines = _time(window.library, window.tokenizer, _lines(tokens))
    assert len(lines) == 4 and all(line["words"] for line in lines)
    assert [type(line["tokens"]) for line in lines] == [ShownTokens, list, AddedTokens, AddedTokens]
    assert lines[1] == today[0] and lines[0]["tokens"].today is lines[1]["tokens"]
    shown = {**today[0], "end": 2.0, "words": [{"start": 0.0, "end": 2.0, "probability": 0.9}]}
    assert lines[0] == shown  # the stand-in lets it reach into the next one
    window.library.generate_with_fallback("encoded", ["prompt"], window.tokenizer, _Options())
    _time(window.library, window.tokenizer, _lines(SHORT), lines[-1]["words"][-1]["end"])
    assert window.library.timed == [0.5, 0.5, today[-1]["words"][-1]["end"]]


def test_another_call_in_between_changes_nothing(window):
    """The lowercase repair decodes a piece while the film's decode waits, and the piece can get lines too."""
    without = _time(_Library(), _tokenizer(), _lines(SHORT))[-1]["words"][-1]["end"]
    tokens, _asked = window()
    library, film, piece = window.library, window.tokenizer, _tokenizer()
    lines = _time(library, film, _lines(tokens))
    library.asked.clear()
    library.generate_with_fallback("encoded", ["prompt"], piece, _Options())
    _time(library, piece, _lines(tokens), 7.0)
    library.generate_with_fallback("encoded", ["prompt"], film, _Options())
    _time(library, film, _lines(SHORT), lines[-1]["words"][-1]["end"])
    assert library.timed == [0.5, 0.5, 7.0, 7.0, without]


def test_a_window_nothing_was_added_to_is_timed_once(window):
    """As ever, also when no line has a word, and in the library's other way, which gives the last end without its name."""
    tokens, _asked = window(second=_Library.first)
    _time(window.library, window.tokenizer, _lines(tokens))
    wordless = [{"start": 0.0, "end": 2.0, "tokens": [BEGIN, BEGIN + 100]}]
    assert _time(window.library, _tokenizer(), wordless)[0]["words"] == []
    assert window.library.add_word_timestamps([_lines(SHORT)], window.tokenizer, "encoded", 3000) == "the end"
    assert window.library.timed == [0.5, 0.5, 0.0]


def _word(start, end, sure=0.9):
    return {"start": start, "end": end, "probability": sure}


@pytest.mark.parametrize(
    ("alone", "together", "kept"),
    [
        ([_word(0.0, 1.0), _word(1.0, 1.9)], [], [_word(0.0, 1.0), _word(1.0, 1.9)]),  # it ends before the added line: as it is
        ([_word(0.0, 1.0), _word(1.0, 2.6)], [], [_word(0.0, 1.0), _word(1.0, 2.0)]),  # it only ends earlier
        ([_word(0.0, 1.0), _word(20.0, 21.0)], [_word(0.1, 1.0), _word(1.5, 2.2)], [_word(0.1, 1.0), _word(1.5, 2.0)]),
        ([_word(20.0, 21.0)], [_word(5.0, 6.0)], None),  # no room for it: nothing is added
    ],
)
def test_todays_last_line_ends_where_the_first_added_one_begins(window, monkeypatch, alone, together, kept):
    """The two timings don't know of each other. Its end alone is still what the next window is told."""
    tokens, _asked = window()

    def timed(_self, segments, *_args, **_kwargs):
        lines = segments[0]
        for line in lines:
            line["words"] = [_word(line["start"], line["end"])]
        lines[0]["words"] = [dict(word) for word in (alone if len(lines) == 1 else together)]
        lines[0].update(start=lines[0]["words"][0]["start"], end=lines[0]["words"][-1]["end"]) if lines[0]["words"] else None

    monkeypatch.setattr(_Library, "add_word_timestamps", timed)
    window()
    lines = _time(window.library, window.tokenizer, _lines(tokens))
    twice = kept not in (None, alone)
    assert len(lines) == (3 + twice if kept else 1)
    assert lines[0]["words"] == (kept or alone) and lines[0]["end"] == (kept or alone)[-1]["end"]
    assert lines[int(twice)]["words"] == alone and isinstance(lines[0]["tokens"], ShownTokens) is twice
    assert window.tokenizer.early_stop.ends == (lines[-1]["words"][-1]["end"], alone[-1]["end"])


def test_added_lines_that_cant_be_timed_stay_out(window, monkeypatch, caplog):
    """More text needs more memory than today's. The film goes on with what it had."""

    def timed(_self, segments, *_args, **_kwargs):
        if len(segments[0]) > 1:
            raise RuntimeError("no room")
        segments[0][0]["words"] = [_word(0.0, 1.8)]

    monkeypatch.setattr(_Library, "add_word_timestamps", timed)
    tokens, _asked = window()
    lines = _time(window.library, window.tokenizer, _lines(tokens))
    assert [line["words"] for line in lines] == [[_word(0.0, 1.8)]] and "no room" in caplog.text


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
        [BEGIN, 7, 8, BEGIN],  # a line without a length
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


def test_an_added_line_never_lies_behind_the_sound(window):
    """The model does write such stamps in a window with less than 30 s of sound."""
    second = [*SHORT, BEGIN + 100, 9, BEGIN + 400, BEGIN + 400, 11, BEGIN + 700]
    assert window(second=_answer(second, -0.2), frames=1200)[0] == second[:7]
    assert window(second=_answer(second, -0.2), frames=1380)[0] == second  # 0.2 s behind it is only rounding


def test_a_window_of_unknown_length_is_left_alone(window):
    """Without the features there's no telling where the sound ends."""
    assert len(window(encode=False)[1]) == 1


def test_a_window_the_library_drops_as_silence_is_left_alone(window):
    """Its text never gets into the subtitle."""
    assert len(window(first=_answer(SHORT, -1.2, no_speech=0.9))[1]) == 1
    assert len(window(first=_answer(SHORT, -0.5, no_speech=0.9))[1]) == 2


@pytest.mark.parametrize(
    "options",
    [
        _Options(patience=8.0),  # as much as the second search has
        _Options(beam_size=10, patience=4.0),  # so has this: it waits for 40 answers too
        _Options(word_timestamps=False),  # a line over a pause the VAD took out would stand for all of it
        _Options(condition_on_previous_text=True),  # the added lines would be the next window's prompt
        _Options(hallucination_silence_threshold=2.0),  # they would count for where it begins
    ],
)
def test_options_without_a_second_search(window, options):
    """Nothing to gain with the first two. With the others more than the added lines would change."""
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
    assert window(second=_answer(second, -0.2))[0] == [*SHORT, *([max(second[2], BEGIN + 100), 9, second[-1]] if taken else [])]


def test_a_line_the_windows_end_cuts_off_is_not_enough(window):
    """The next window begins behind it, so half a line would be all there is of it."""
    assert window(second=_answer([*SHORT, BEGIN + 100, 9, 10], -0.2))[0] == SHORT


@pytest.mark.parametrize("options", [_Options(beam_size=1), _Options(beam_size=3, patience=2.0)])
def test_the_second_search_always_asks_the_same(window, options):
    """With one candidate the first search takes the first answer that ends, so it needs the second one most."""
    tokens, asked = window(options=options)
    assert tokens == LONG and (asked[1][1].beam_size, asked[1][1].patience) == (5, 8.0)


@pytest.mark.parametrize(("sure", "taken"), [(0.70, True), (0.69, False), (0.0, False)])
def test_lines_the_model_was_unsure_of_stay_out(window, monkeypatch, caplog, sure, taken):
    """One number for the whole place. Today's own words don't count for it, and today's lines are as if nothing was found."""

    def timed(_self, segments, *_args, **_kwargs):
        for line, certainty in zip(segments[0], [1.0, sure - 0.1, sure + 0.1]):
            line["words"] = [_word(line["start"], line["end"], certainty)]

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(_Library, "add_word_timestamps", timed)
    tokens, _asked = window()
    lines = _time(window.library, window.tokenizer, _lines(tokens))
    assert len(lines) == (3 if taken else 1) and lines[0]["words"] == [_word(0.0, 2.0, 1.0)]
    assert ("again: taken" if taken else f"again: left out, its words are too unsure ({sure:.2f})") in caplog.text


@pytest.mark.parametrize(
    ("second", "added"),
    [
        # today's last line in two: its second half ends behind the stamp, but its words are in today's answer already
        ([BEGIN, 7, BEGIN + 95, BEGIN + 95, 8, BEGIN + 110, BEGIN + 110, 9, BEGIN + 400], [BEGIN + 110, 9, BEGIN + 400]),
        # today's last line closed 0.8 s earlier: the next one has none of its words, so it's new wherever it begins
        ([BEGIN, 7, 8, BEGIN + 60, BEGIN + 60, 9, BEGIN + 400], [BEGIN + 100, 9, BEGIN + 400]),
        # and one that lies before the stamp altogether stays out
        ([BEGIN, 7, 8, BEGIN + 50, BEGIN + 50, 5, BEGIN + 90, BEGIN + 90, 9, BEGIN + 400], [BEGIN + 100, 9, BEGIN + 400]),
        # the same words much later are other ones
        ([BEGIN, 5, 6, BEGIN + 100, BEGIN + 100, 9, 5, 7, 8, BEGIN + 400], [BEGIN + 100, 9, 5, 7, 8, BEGIN + 400]),
    ],
)
def test_what_is_new_is_told_by_the_words(window, second, added):
    """The second answer can put its stamps elsewhere around today's last line."""
    assert window(second=_answer(second, -0.2))[0] == [*SHORT, *added]


def _said(window, today, longer):
    """What was added to today's line, for answers in words: line by line, 2 s each, the longer one's with 2 s in between."""
    texts = [today, *longer]
    first = [BEGIN, 0, BEGIN + 100]
    second = [token for place in range(1, len(texts)) for token in (BEGIN + 200 * (place - 1), place, BEGIN + 200 * place - 100)]
    window()
    window.tokenizer.decode = lambda tokens: " ".join(texts[token] for token in tokens if token < BEGIN)
    window.library.asked.clear()
    window.library.first, window.library.second = _answer(first), _answer(second, -0.2)
    got = window.library.generate_with_fallback("encoded", ["prompt"], window.tokenizer, _Options())[0].sequences_ids[0]
    assert got[:3] == first
    return [texts[token] for token in got[3:] if token < BEGIN]


@pytest.mark.parametrize(
    ("today", "longer", "added"),
    [
        ("...", ["...", "Go on.", "Run!"], ["Go on.", "Run!"]),  # no letters to look for, so the stamp tells
        ("Hey.", ["Eh.", "Hey, you!", "Run!"], ["Hey, you!", "Run!"]),  # a short word is only looked for in its place
        ("No, no, no.", ["No, no.", "No.", "No, I said no."], ["No, I said no."]),  # the last "no" is another one
        ("La la la la la la la la.", ["La la la la la la.", "La la.", "Stop."], ["Stop."]),  # and the first place isn't it either
        ("Yeah.", ["Yeah.", "Yeah."], []),  # said once more: nothing is added, so today's line needn't make room
        ("Yeah.", ["Yeah.", "Yeah.", "Run!"], ["Run!"]),
    ],
)
def test_where_todays_words_end_in_the_longer_answer(window, today, longer, added):
    """At the place nearest to where they end today."""
    assert _said(window, today, longer) == added


def test_nothing_is_searched_again_for_the_lowercase_repair(window):
    """Also with one such decode inside another, and only until it's over."""
    with fw_early_stop.nothing_searched_again():
        with fw_early_stop.nothing_searched_again():
            assert window()[0] == SHORT
        assert window()[0] == SHORT
    assert window()[0] == LONG


TWO = [BEGIN, 7, BEGIN + 50, BEGIN + 50, 8, BEGIN + 100]


@pytest.mark.parametrize(
    ("today", "alone", "together", "shown", "told"),
    [
        # timed together, today's last line would begin before the one before it ends, at 1.2 s, or its last word, at 1.3 s
        (TWO, [(0.0, 1.2), (6.0, 7.0)], [(0.0, 0.4), (0.5, 1.8), (2.0, 8.0)], [(0.0, 1.2), (1.3, 1.8), (6.0, 7.0), (2.0, 8.0)], "taken"),
        # the library drops a line without a length: it would leave today's own late one, on top of the added line
        (TWO, [(0.0, 1.2), (6.0, 7.0)], [(0.0, 0.4), (0.5, 1.0), (2.0, 8.0)], [(0.0, 1.2), (6.0, 7.0)], "no room behind the last line"),
        # and it drops such an added line, so today's has nothing to make room for
        (SHORT, [(0.0, 2.6)], [(0.0, 1.9), (2.0, 2.0), (3.0, 3.0)], [(0.0, 2.6)], "its lines have no length"),
        (SHORT, [(0.0, 2.6)], [(0.0, 1.9), (2.0, 2.0), (3.0, 8.0)], [(0.0, 2.6), (3.0, 8.0)], "taken"),
    ],
)
def test_lines_never_lie_on_top_of_each_other(window, monkeypatch, caplog, today, alone, together, shown, told):
    """The two timings don't know of each other. Each word here ends 0.1 s behind its line when it's timed alone."""

    def timed(_self, segments, *_args, **_kwargs):
        first_time = len(segments[0]) == len(alone)
        for line, (start, end) in zip(segments[0], alone if first_time else together):
            line.update(start=start, end=end, words=[_word(start, end + 0.1 * first_time)])

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(_Library, "add_word_timestamps", timed)
    behind = [BEGIN + 100, 9, BEGIN + 400] if today is TWO else [BEGIN + 100, 9, BEGIN + 150, BEGIN + 150, 10, BEGIN + 400]
    tokens, _asked = window(first=_answer(today), second=_answer([*today, *behind], -0.2))
    lines = _time(window.library, window.tokenizer, _lines(tokens))
    assert [(line["start"], line["end"]) for line in lines] == shown
    assert caplog.messages[-1].endswith(told)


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


def test_a_worker_asked_to_stop_searches_no_window_again(window, monkeypatch):
    """The parent waits 30 s for the end of the stream, then it ends the worker, and the model has to load again. A slow processor
    can need longer for a window and its second search."""
    parent, child = multiprocessing.Pipe()
    monkeypatch.setitem(vars(worker_runtime)["_STREAM"], "conn", child)
    asked = window()[1]
    assert len(asked) == 2  # nobody has asked it to stop
    parent.send({"control": "cancel"})
    with pytest.raises(worker_runtime.CancelledByParent):
        window()
    assert len(window.library.asked) == 1


def test_a_library_without_these_methods_still_loads(caplog):
    """An update may move them. The switch then does nothing, and says so."""
    fw_early_stop.listen_on(type("WhisperModel", (), {}))
    assert "FW_EARLY_STOP_SEARCH does nothing" in caplog.text
