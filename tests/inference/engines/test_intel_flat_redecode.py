"""intel_flat_redecode: lowercase streams decoded again, kept only when the re-decode is better."""

from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import intel_beam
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


def _engine(monkeypatch, chunks, words=None):
    """intel_beam.generate replaced: returns ``chunks`` and records the clip and hotwords it was given."""
    calls = []

    def fake(_engine, audio, gen_config):
        calls.append((len(audio), gen_config.hotwords))
        return SimpleNamespace(chunks=chunks, words=words, language="en")

    monkeypatch.setattr(intel_beam, "generate", fake)
    return calls


def test_three_lowercase_segments_in_a_row_are_a_stream_from_the_segment_before():
    """The stream starts one segment early, on the sentence it continues."""
    assert flat.streams(STREAM) == [(0, 4)]
    assert not flat.streams(STREAM[:3])


def test_a_short_or_punctuated_line_is_not_lowercase():
    """Under three words, a capital or sentence punctuation each rule a line out."""
    assert not flat.is_flat(_chunk(0, 1, "oh no"))
    assert not flat.is_flat(_chunk(0, 1, "only Dead men keep"))
    assert not flat.is_flat(_chunk(0, 1, "only dead men, keep"))


def test_a_better_redecode_replaces_the_stream_and_its_words(monkeypatch):
    """Accepted: the stream's segments and words are swapped for the re-decode's, moved onto the chunk."""
    calls = _engine(monkeypatch, REDECODED, [_word(2.0, 2.4, " Only")])
    gen_config = SimpleNamespace(hotwords="caller's")
    result = SimpleNamespace(chunks=list(STREAM), words=[_word(3.0, 3.2, " only"), _word(11.2, 11.5, " Why?")], language="en")
    out = flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), gen_config, result)
    assert [c.text for c in out.chunks] == [c.text for c in REDECODED] + ["Why?"]
    assert [w.word for w in out.words] == [" Only", " Why?"]
    assert calls == [(16000 * 11, "caller's " + flat.STYLE_TEXT)] and gen_config.hotwords == "caller's"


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
    out = flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), SimpleNamespace(hotwords=None), result)
    assert [c.text for c in out.chunks] == [c.text for c in STREAM]
    assert out.words is None


def test_switched_off_or_nothing_to_do_returns_the_result_as_it_was(monkeypatch):
    """With the switch off, or no stream, generate isn't called again and the result comes back unchanged."""
    calls = _engine(monkeypatch, REDECODED)
    result = SimpleNamespace(chunks=list(STREAM), words=None, language="en")
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE", False)
    assert flat.repair(None, np.zeros(10), SimpleNamespace(hotwords=None), result) is result
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE", True)
    plain = SimpleNamespace(chunks=REDECODED, words=None, language="en")
    assert flat.repair(None, np.zeros(10), SimpleNamespace(hotwords=None), plain) is plain
    assert not calls


def test_an_open_end_stays_open(monkeypatch):
    """A re-decoded chunk whose end is -1 (unclosed) keeps -1 after the move onto the chunk."""
    _engine(monkeypatch, REDECODED[:-1] + [_chunk(6.0, -1, "Fury, why have you called?")])
    result = SimpleNamespace(chunks=list(STREAM), words=None, language="en")
    out = flat.repair(None, np.zeros(16000 * 20, dtype=np.float32), SimpleNamespace(hotwords=None), result)
    assert (out.chunks[3].start_ts, out.chunks[3].end_ts) == (6.0, -1)


def test_the_style_text_goes_after_hotwords_already_set():
    """A request's own hotwords (names, say) are kept, with the style text after them."""
    assert flat.with_style(None) == flat.STYLE_TEXT
    assert flat.with_style("  ") == flat.STYLE_TEXT
    assert flat.with_style("Mater, Sally") == "Mater, Sally " + flat.STYLE_TEXT
