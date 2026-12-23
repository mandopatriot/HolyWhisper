"""intel_flat_redecode: lowercase streams decoded again, kept only when the re-decode is better."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from modules.core import config_intel
from modules.inference.engines import intel_beam, intel_engine
from modules.inference.engines import intel_flat_redecode as flat


def _chunk(start, end, text):
    return SimpleNamespace(start_ts=start, end_ts=end, text=text)


def _word(start, end, word):
    return SimpleNamespace(start_ts=start, end_ts=end, word=word)


STREAM = [
    _chunk(0.0, 2.0, "Scandinavian cemetery."),
    _chunk(2.0, 5.0, "only dead men keep secrets"),
    _chunk(5.0, 8.0, "you taught me that son"),
    _chunk(8.0, 11.0, "fury why have you called"),
    _chunk(11.0, 12.0, "Why?"),
]
REDECODED = [
    _chunk(0.0, 2.0, "Scandinavian cemetery."),
    _chunk(2.0, 4.0, "Only dead men keep secrets."),
    _chunk(4.0, 6.0, "You taught me that, son."),
    _chunk(6.0, 9.0, "Fury, why have you called?"),
]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE", True)


def _config(hotwords=None, language="<|en|>"):
    return SimpleNamespace(hotwords=hotwords, language=language)


def _engine(monkeypatch, chunks, words=None):
    """intel_beam.generate replaced: returns ``chunks`` and records the clip and hotwords it was given."""
    calls = []

    def fake(_engine, audio, gen_config):
        calls.append((len(audio), gen_config.hotwords, float(audio[0]) if len(audio) else None))
        return SimpleNamespace(chunks=chunks, words=words, language="en")

    monkeypatch.setattr(intel_beam, "generate", fake)
    return calls


def test_three_lowercase_segments_in_a_row_are_a_stream_from_the_segment_before():
    """The stream starts one segment early, on the sentence it continues."""
    assert flat.streams(STREAM) == [(0, 4)]
    assert not flat.streams(STREAM[:3])


SHORT_BETWEEN = [
    _chunk(0.0, 2.0, "Scandinavian cemetery."),
    _chunk(2.0, 5.0, "only dead men keep secrets"),
    _chunk(5.0, 5.5, "you know"),
    _chunk(6.0, 8.0, "you taught me that"),
    _chunk(8.0, 8.5, "son"),
    _chunk(11.0, 12.0, "Why?"),
]


def test_a_line_of_one_or_two_words_does_not_end_a_stream():
    """People say short things too: "you know" and "son" belong to the lowercase stream around them, also at its end."""
    assert flat.streams(SHORT_BETWEEN, short=True) == [(0, 5)]


@pytest.mark.parametrize("switch, word_times, clips", [(False, True, 0), (True, False, 0), (True, True, 1)])
def test_short_lines_count_only_with_the_switch_and_word_times(monkeypatch, switch, word_times, clips):
    """INTEL_FLAT_REDECODE_SHORT is off by default, and without word times it changes nothing."""
    assert config_intel.INTEL_FLAT_REDECODE_SHORT is False
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE_SHORT", switch)
    calls = _engine(monkeypatch, REDECODED)
    config = SimpleNamespace(hotwords=None, language="<|en|>", word_timestamps=word_times)
    result = SimpleNamespace(chunks=list(SHORT_BETWEEN), words=None, language="en")
    flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), config, result)
    assert len(calls) == clips


def _short_on(monkeypatch, new, words=None, chunks=None, old_words=None):
    """The result with both new settings on, a request with word times, and ``new`` as the second decode."""
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE_SHORT", True)
    monkeypatch.setattr(config_intel, "FLAT_REDECODE_KEEP_WORDS", True)
    _engine(monkeypatch, new, words)
    config = SimpleNamespace(hotwords=None, language="<|en|>", word_timestamps=True)
    result = SimpleNamespace(chunks=list(chunks or SHORT_BETWEEN), words=old_words, language="en")
    return flat.repair(SimpleNamespace(word_lead=0.0), np.zeros(16000 * 80, dtype=np.float32), config, result)


def test_a_stream_with_short_lines_keeps_its_words_and_times(monkeypatch, caplog):
    """The second decode misheard "son" and dropped "know": both stay, and only capitals and marks come from it."""
    new = [
        _chunk(0.0, 5.0, "Scandinavian cemetery. Only dead men keep secrets."),
        _chunk(5.0, 8.5, "You, you taught me that, sun."),
    ]
    spoken = " ".join(c.text for c in SHORT_BETWEEN).split()
    old_words = [_word(k * 0.6, k * 0.6 + 0.5, f" {word}") for k, word in enumerate(spoken[:-1])] + [_word(11.0, 11.4, " Why?")]
    with caplog.at_level("INFO"):
        out = _short_on(monkeypatch, new, [_word(2.0, 2.4, " Only")], old_words=old_words)
    assert [c.text for c in out.chunks[1:]] == ["Only dead men keep secrets.", "You, know", "you taught me that,", "son", "Why?"]
    assert [(c.start_ts, c.end_ts) for c in out.chunks] == [(c.start_ts, c.end_ts) for c in SHORT_BETWEEN]
    assert [w.start_ts for w in out.words] == [w.start_ts for w in old_words]
    assert [w.word.lower().rstrip(",.?") for w in out.words] == [w.word.lower().rstrip(",.?") for w in old_words]
    assert "".join(w.word for w in out.words).split() == " ".join(c.text for c in out.chunks).split()
    assert caplog.messages == [
        "[Intel] Kept the words of a lowercase stream with short lines at 0.0-8.5 s, with the re-decode's capitals and punctuation."
    ]


def test_a_stream_with_short_lines_stays_when_the_second_decode_says_something_else(monkeypatch):
    """Under 80% of the words: nothing is taken from it."""
    out = _short_on(monkeypatch, [_chunk(0.0, 8.5, "Scandinavian cemetery. Only dead men, he said.")])
    assert [c.text for c in out.chunks] == [c.text for c in SHORT_BETWEEN]


LONG_ONE = [_chunk(0.0, 11.0, "Scandinavian cemetery. Only dead men keep secrets. You taught me that, son. Fury, why have you called?")]


@pytest.mark.parametrize(
    ("new", "new_words"),
    [(LONG_ONE, [_word(2.0, 2.4, " Only")]), (REDECODED, None)],
    ids=["one-segment-for-the-stretch", "no-word-times"],
)
def test_a_second_decode_without_the_lines_or_the_word_times_does_not_replace_them(monkeypatch, new, new_words):
    """It passes today's tests, and with the setting on the stream still keeps its lines and word times."""
    old_words = [_word(3.0, 3.2, " only"), _word(5.0, 5.2, " you")]
    out = _short_on(monkeypatch, new, new_words, STREAM, old_words)
    assert [c.text for c in out.chunks[1:4]] == ["Only dead men keep secrets.", "You taught me that, son.", "Fury, why have you called?"]
    assert [(c.start_ts, c.end_ts) for c in out.chunks] == [(c.start_ts, c.end_ts) for c in STREAM]
    assert [w.start_ts for w in out.words] == [3.0, 5.0]


def test_word_times_elsewhere_in_the_chunk_do_not_count_for_a_stream_without_them(monkeypatch):
    """The stream had no word times to lose, so a second decode without them replaces it."""
    out = _short_on(monkeypatch, REDECODED, None, STREAM, [_word(11.2, 11.5, " Why?")])
    assert [c.end_ts for c in out.chunks] == [c.end_ts for c in REDECODED] + [12.0]
    assert [w.word for w in out.words] == [" Why?"]


@pytest.mark.parametrize("keep_words, lines", [(False, 1), (True, 5)])
def test_a_second_decode_without_the_lines_is_let_in_as_before_without_keep_words(monkeypatch, keep_words, lines):
    """Only FLAT_REDECODE_KEEP_WORDS refuses one long segment; without it nothing changes for streams found today."""
    monkeypatch.setattr(config_intel, "FLAT_REDECODE_KEEP_WORDS", keep_words)
    _engine(monkeypatch, LONG_ONE)
    result = SimpleNamespace(chunks=list(STREAM[:4]), words=None, language="en")
    out = flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), _config(), result)
    assert len(out.chunks) == min(lines, 4)


def test_a_stream_without_short_lines_is_replaced_as_before_with_the_settings_on(monkeypatch):
    """The settings add streams and help refused re-decodes, and leave an accepted one alone."""
    out = _short_on(monkeypatch, REDECODED, [_word(2.0, 2.4, " Only")], STREAM, [_word(3.0, 3.2, " only")])
    assert [c.end_ts for c in out.chunks] == [c.end_ts for c in REDECODED] + [12.0]
    assert [w.start_ts for w in out.words] == [2.0]


def test_a_stream_of_each_kind_in_one_chunk(monkeypatch):
    """The stream with short lines comes first and keeps its segments, so the later one is still found where it was."""
    later = [_chunk(c.start_ts + 20.0, c.end_ts + 20.0, c.text) for c in STREAM]
    out = _short_on(monkeypatch, REDECODED, None, SHORT_BETWEEN + later)
    assert len(out.chunks) == len(SHORT_BETWEEN) + len(REDECODED) + 1
    assert out.chunks[7].text == "Only dead men keep secrets." and out.chunks[7].end_ts == 24.0


def test_two_lines_of_a_stream_need_three_words():
    """A few "mm-hmm" in a row, or one lowercase line between them, aren't a stream."""
    hums = [_chunk(k, k + 1, "mm-hmm") for k in range(5)]
    assert not flat.streams(hums, short=True)
    assert not flat.streams([*hums[:2], _chunk(2, 4, "only dead men keep secrets"), *hums[3:]], short=True)


@pytest.mark.parametrize("last", [_chunk(11.0, -1, "and"), _chunk(60.0, 61.0, "and")], ids=["no-end", "over-45-seconds"])
def test_a_short_line_that_spoils_the_clip_is_left_out_of_it(last):
    """Three longer lines were a stream without the short one after them, so they still are."""
    assert flat.streams([*STREAM[:4], last], short=True) == [(0, 4)]


def test_a_short_or_punctuated_line_is_not_lowercase():
    """Under three words, a capital or sentence punctuation each rule a line out."""
    assert not flat.is_flat(_chunk(0, 1, "oh no"))
    assert not flat.is_flat(_chunk(0, 1, "only Dead men keep"))
    assert not flat.is_flat(_chunk(0, 1, "only dead men, keep"))


def test_a_better_redecode_replaces_the_stream_and_its_words(monkeypatch):
    """Accepted: the stream's segments and words are swapped for the re-decode's, moved onto the chunk."""
    calls = _engine(monkeypatch, REDECODED, [_word(2.0, 2.4, " Only")])
    gen_config = _config("caller's")
    result = SimpleNamespace(chunks=list(STREAM), words=[_word(3.0, 3.2, " only"), _word(11.2, 11.5, " Why?")], language="en")
    out = flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), gen_config, result)
    assert [c.text for c in out.chunks] == [c.text for c in REDECODED] + ["Why?"]
    assert [w.word for w in out.words] == [" Only", " Why?"]
    assert calls == [(16000 * 11, "caller's " + flat.STYLE_TEXT, 0.0)] and gen_config.hotwords == "caller's"


@pytest.mark.parametrize(
    "new",
    [
        [_chunk(0.0, 11.0, "only dead men keep secrets you taught me that son fury why have you called")],
        [_chunk(0.0, 11.0, "Completely different words here.")],
        [_chunk(0.0, 3.0, "Only dead men."), _chunk(3.0, 6.0, "Only dead men."), _chunk(6.0, 9.0, "Only dead men.")],
        [_chunk(0.0, 11.0, "Only dead men keep secrets. I don't know, sir! You taught me that son fury why have you called.")],
    ],
    ids=["still-lowercase", "different-words", "a-loop", "echoes-the-style-text"],
)
def test_a_worse_redecode_keeps_the_original(monkeypatch, new):
    """No capitals, other words, a repeated line, or an echo of the style text: the stream stays."""
    _engine(monkeypatch, new)
    result = SimpleNamespace(chunks=list(STREAM), words=None, language="en")
    out = flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), _config(), result)
    assert [c.text for c in out.chunks] == [c.text for c in STREAM]
    assert out.words is None


def test_switched_off_or_nothing_to_do_returns_the_result_as_it_was(monkeypatch):
    """With the switch off, or no stream, generate isn't called again and the result comes back unchanged."""
    calls = _engine(monkeypatch, REDECODED)
    result = SimpleNamespace(chunks=list(STREAM), words=None, language="en")
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE", False)
    assert flat.repair(None, np.zeros(10), _config(), result) is result
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE", True)
    plain = SimpleNamespace(chunks=REDECODED, words=None, language="en")
    assert flat.repair(None, np.zeros(10), _config(), plain) is plain
    assert not calls


def test_an_open_end_stays_open(monkeypatch):
    """A re-decoded chunk whose end is -1 (unclosed) keeps -1 after the move onto the chunk."""
    _engine(monkeypatch, REDECODED[:-1] + [_chunk(6.0, -1, "Fury, why have you called?")])
    result = SimpleNamespace(chunks=list(STREAM), words=None, language="en")
    out = flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), _config(), result)
    assert (out.chunks[3].start_ts, out.chunks[3].end_ts) == (6.0, -1)


def test_the_style_text_goes_after_hotwords_already_set():
    """A request's own hotwords (names, say) are kept, with the style text after them."""
    assert flat.with_style(None) == flat.STYLE_TEXT
    assert flat.with_style("  ") == flat.STYLE_TEXT
    assert flat.with_style("Mater, Sally") == "Mater, Sally " + flat.STYLE_TEXT


def test_a_stream_later_in_the_chunk_is_cut_and_moved_from_its_own_offset(monkeypatch):
    """A stream 20 s into the chunk: the clip starts at 20 s of the chunk's audio, and its times come back shifted by 20 s."""
    lead = [_chunk(0.0, 20.0, "Earlier, an ordinary line.")]
    later = lead + [_chunk(c.start_ts + 20.0, c.end_ts + 20.0, c.text) for c in STREAM]
    audio = np.zeros(16000 * 40, dtype=np.float32)
    audio[16000 * 20] = 0.5  # the first sample of the stream's clip
    calls = _engine(monkeypatch, REDECODED, [_word(2.0, 2.4, " Only")])
    result = SimpleNamespace(chunks=later, words=[_word(23.0, 23.2, " only"), _word(31.2, 31.5, " Why?")], language="en")
    out = flat.repair(None, audio, _config(), result)
    assert calls[0][0] == 16000 * 11 and calls[0][2] == 0.5
    assert [(c.start_ts, c.end_ts) for c in out.chunks[1:5]] == [(20.0, 22.0), (22.0, 24.0), (24.0, 26.0), (26.0, 29.0)]
    assert [(w.start_ts, w.word) for w in out.words] == [(22.0, " Only"), (31.2, " Why?")]


def test_a_stream_ending_on_an_open_segment_is_left_alone(monkeypatch):
    """A last segment with no end (-1) would make the clip stop where that segment starts: no re-decode."""
    calls = _engine(monkeypatch, REDECODED)
    open_tail = STREAM[:3] + [_chunk(8.0, -1, "fury why have you called")]
    result = SimpleNamespace(chunks=open_tail, words=None, language="en")
    assert flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), _config(), result) is result
    assert not calls


def test_capitals_outside_ascii_count():
    """Text like "Éste es mi hermano" is capitalised; only text without any capital is lowercase."""
    assert not flat.is_flat(_chunk(0, 1, "Éste es mi hermano"))
    assert flat.is_flat(_chunk(0, 1, "éste es mi hermano"))


def test_the_words_around_a_stream_stay_with_their_own_lines(monkeypatch):
    """Word times run early by the model's lead: the next line's "Why?" at 10.9 s is kept, the stream's "only" at 1.9 s goes."""
    _engine(monkeypatch, REDECODED, [_word(2.0, 2.4, " Only")])
    words = [_word(1.9, 2.2, " only"), _word(10.4, 10.7, " called"), _word(10.9, 11.4, " Why?")]
    result = SimpleNamespace(chunks=[_chunk(0.0, 2.0, "Hm."), *STREAM[1:]], words=words, language="en")
    monkeypatch.setattr(flat, "streams", lambda *_: [(1, 4)])
    out = flat.repair(SimpleNamespace(word_lead=0.17), np.zeros(16000 * 12, dtype=np.float32), _config(), result)
    assert [w.word for w in out.words] == [" Only", " Why?"]


def test_a_line_decoded_twice_elsewhere_keeps_its_order(monkeypatch):
    """A window's abandoned words before the stream stay before the second go at them, which is how they are told apart."""
    _engine(monkeypatch, REDECODED, [_word(2.0, 2.4, " Only")])
    abandoned = [_word(27.0, 27.4, " We"), _word(27.8, 28.2, " leave")]
    again = [_word(27.1, 27.5, " We"), _word(28.3, 28.6, " leave")]
    later = [_chunk(27.0, 30.0, "We leave."), *(_chunk(c.start_ts + 40.0, c.end_ts + 40.0, c.text) for c in STREAM)]
    result = SimpleNamespace(chunks=later, words=[*abandoned, *again, _word(43.0, 43.2, " only")], language="en")
    out = flat.repair(SimpleNamespace(word_lead=0.0), np.zeros(16000 * 60, dtype=np.float32), _config(), result)
    assert [(w.start_ts, w.word) for w in out.words] == [(w.start_ts, w.word) for w in abandoned + again] + [(42.0, " Only")]


def test_an_abandoned_try_that_runs_into_the_stream_does_not_pull_the_new_words_forward(monkeypatch):
    """The first go at a line ran on to 42.5 s, past the stream's start: the new words still follow the second go at it."""
    _engine(monkeypatch, REDECODED, [_word(2.0, 2.4, " Only")])
    words = [_word(39.0, 39.4, " We"), _word(42.5, 42.9, " leave"), _word(39.1, 39.5, " We"), _word(39.8, 40.2, " leave")]
    later = [_chunk(39.0, 40.0, "We leave."), *(_chunk(c.start_ts + 40.0, c.end_ts + 40.0, c.text) for c in STREAM)]
    result = SimpleNamespace(chunks=later, words=words, language="en")
    monkeypatch.setattr(flat, "streams", lambda *_: [(1, 5)])
    out = flat.repair(SimpleNamespace(word_lead=0.0), np.zeros(16000 * 60, dtype=np.float32), _config(), result)
    assert [w.start_ts for w in out.words] == [39.0, 39.1, 39.8, 42.0]


def test_repeated_words_are_counted_once_each():
    """A re-decode that keeps one "the" of four keeps a quarter of those words, not all of them."""
    assert flat._overlap("the cat", "the the the the") == pytest.approx(0.25)
    assert flat._overlap("the the cat", "the the cat") == pytest.approx(1.0)


def test_no_redecode_before_the_language_is_fixed(monkeypatch):
    """An auto-detected request's first chunk: the clip could detect another language, so the stream stays."""
    calls = _engine(monkeypatch, REDECODED)
    result = SimpleNamespace(chunks=list(STREAM), words=None, language="en")
    assert flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), _config(language=None), result) is result
    assert not calls


def test_a_failed_redecode_keeps_the_original(monkeypatch, caplog):
    """The re-decode is a quality pass: if its generate() raises, the chunk keeps its first decode."""

    def broken(_engine, _audio, _gen_config):
        raise RuntimeError("device lost")

    monkeypatch.setattr(intel_beam, "generate", broken)
    result = SimpleNamespace(chunks=list(STREAM), words=None, language="en")
    out = flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), _config(), result)
    assert [c.text for c in out.chunks] == [c.text for c in STREAM]
    assert "the re-decode failed: device lost" in caplog.text


def test_compose_forwards_the_switch_with_the_codes_default():
    """docker-compose.yml passes both switches through, with the same defaults as the code."""
    compose = yaml.safe_load((Path(__file__).resolve().parents[3] / "docker-compose.yml").read_text(encoding="utf-8"))
    passed = compose["services"]["whisper-pro-asr"]["environment"]
    assert "INTEL_FLAT_REDECODE=${INTEL_FLAT_REDECODE:-true}" in passed
    assert "INTEL_FLAT_REDECODE_SHORT=${INTEL_FLAT_REDECODE_SHORT:-false}" in passed


def test_an_auto_language_request_is_repaired_from_its_second_chunk_on():
    """No language on the first chunk: skipped. The engine then locks the detected language into gen_config,
    so every later chunk of the same request is repaired."""
    gen_config = SimpleNamespace(hotwords=None, language=None, lang_to_id={"<|en|>": 50259, "<|ko|>": 50264})
    assert flat._to_repair(list(STREAM), gen_config) == []
    engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)
    engine.requested_tokens = None
    engine.device = "GPU"  # the English token cap follows the engine's device (#66)
    engine._lock_first_chunk_language("en", gen_config, SimpleNamespace(language=None))
    assert gen_config.language == "<|en|>"
    assert flat._to_repair(list(STREAM), gen_config) == [(0, 4)]
