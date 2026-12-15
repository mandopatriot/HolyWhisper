"""intel_loop_redecode: decoder loops decoded again, kept only when the re-decode is no loop itself."""

from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import intel_beam
from modules.inference.engines import intel_flat_redecode as flat
from modules.inference.engines import intel_loop_redecode as loop


def _chunk(start, end, text):
    return SimpleNamespace(start_ts=start, end_ts=end, text=text)


SORRY = SimpleNamespace(text=" I'm sorry.")
HOLD = SimpleNamespace(text=" I was just trying to get a hold of you.")
LOOPED = [_chunk(0.0, 2.0, "Hello there.")] + [_chunk(2.0 + k, 3.0 + k, "I'm sorry.") for k in range(8)] + [_chunk(10.0, 12.0, "Bye.")]
FIXED = [_chunk(0.0, 3.0, "I'm sorry."), _chunk(3.0, 6.0, "I was just trying to get a hold of you."), _chunk(6.0, 8.0, "Where were you?")]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_LOOP_REDECODE", True)
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE", True)


def _engine(monkeypatch, chunks):
    calls = []

    def fake(_engine, audio, gen_config):
        calls.append((len(audio), gen_config.hotwords))
        return SimpleNamespace(chunks=chunks, words=None, language="en")

    monkeypatch.setattr(intel_beam, "generate", fake)
    return calls


def _config(language="<|en|>"):
    return SimpleNamespace(hotwords=None, language=language)


def test_six_or_more_identical_short_segments_are_a_loop():
    assert loop.loop_spans(LOOPED) == [(1, 9)]
    assert not loop.loop_spans(LOOPED[:6] + LOOPED[9:])  # five in a row is left to the repeat filter


def test_a_long_repeated_line_is_not_a_loop():
    long_lines = [_chunk(3.0 * k, 3.0 * k + 3.0, "McQueen's leaving in the truck!") for k in range(7)]
    assert not loop.loop_spans(long_lines)


@pytest.mark.parametrize(("times", "accepted"), [(7, False), (4, False), (3, True)])
def test_a_28_segment_loop_replaced_by_a_repeated_pair(times, accepted):
    """The S01E05 shape: 28 x "I'm sorry." became the pair x 7, which passed the old halving test and was collapsed."""
    assert loop.better([SORRY, HOLD] * times, [SORRY] * 28) is accepted


def test_a_short_loop_allows_fewer_repeats():
    """A 6-segment loop: at most 2 repeats of one line (6 // 2), below the cap of 3."""
    assert loop.better([SORRY, HOLD] * 2, [SORRY] * 6) is True
    assert loop.better([SORRY, HOLD] * 3, [SORRY] * 6) is False


def test_an_accepted_redecode_replaces_the_loop(monkeypatch):
    calls = _engine(monkeypatch, FIXED)
    result = SimpleNamespace(chunks=list(LOOPED), words=None, language="en")
    out = loop.repair(None, np.zeros(16000 * 20, dtype=np.float32), _config(), result)
    assert [c.text for c in out.chunks] == [
        "Hello there.",
        "I'm sorry.",
        "I was just trying to get a hold of you.",
        "Where were you?",
        "Bye.",
    ]
    assert calls == [(16000 * 8, flat.STYLE_TEXT)]


def test_an_echo_of_the_style_text_is_refused(monkeypatch):
    _engine(monkeypatch, [_chunk(0.0, 8.0, "Yes. What's that? I don't know, sir! Something else entirely.")])
    result = SimpleNamespace(chunks=list(LOOPED), words=None, language="en")
    out = loop.repair(None, np.zeros(16000 * 20, dtype=np.float32), _config(), result)
    assert [c.text for c in out.chunks] == [c.text for c in LOOPED]


def test_switched_off_or_no_language_leaves_the_result(monkeypatch):
    calls = _engine(monkeypatch, FIXED)
    result = SimpleNamespace(chunks=list(LOOPED), words=None, language="en")
    assert loop.repair(None, np.zeros(10), _config(language=None), result) is result
    monkeypatch.setattr(config_intel, "INTEL_LOOP_REDECODE", False)
    assert loop.repair(None, np.zeros(10), _config(), result) is result
    assert not calls


def test_redecoded_runs_loops_then_lowercase_streams(monkeypatch):
    """Both passes run on one chunk's result; nothing to do returns it unchanged."""
    calls = _engine(monkeypatch, FIXED)
    plain = SimpleNamespace(chunks=[_chunk(0.0, 2.0, "Hello there.")], words=None, language="en")
    assert loop.redecoded(None, np.zeros(10), _config(), plain) is plain
    assert not calls
