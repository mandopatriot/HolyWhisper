"""Decoder-loop guards: the compression-ratio drop, same-start collapses, beam no_repeat_ngram_size."""

import importlib
import logging
import os
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config_intel, config_loop_guards, subtitle_layout
from modules.inference.engines import intel_beam
from modules.inference.pipeline import post_processing

#: The A380 shape (beam search, Bubble Guppies 14:06): a real start, then one token 220 times.
_LOOP = "Oh, I have " + "a, " * 220
#: The most repetitive real lines in the test set: a human caption (2.83) and a chant (2.65).
_REAL = ["BING BING BING BING BING BING BING BING BING BING--", "McQueen! McQueen! McQueen! McQueen! McQueen! McQueen!"]


@pytest.fixture(autouse=True)
def _reload_after():
    yield
    importlib.reload(config_loop_guards)
    importlib.reload(config_intel)


def _processed(segments):
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", []):
        return post_processing.post_process_results({"segments": segments})["segments"]


def _seg(start, text):
    return {"start": start, "end": start + 1.0, "text": text, "probability": 0.9}


def test_a_looping_segment_is_dropped_and_real_repetition_kept():
    """The loop compresses ~26 times and goes; the most repetitive real lines stay."""
    assert post_processing.compression_ratio(_LOOP) > 20
    assert all(post_processing.compression_ratio(text) < 3 for text in _REAL)
    kept = _processed([_seg(0.0, _LOOP)] + [_seg(10.0 + i, text) for i, text in enumerate(_REAL)])
    assert [seg["text"] for seg in kept] == _REAL


def test_a_ratio_of_zero_turns_the_drop_off():
    """HALLUCINATION_COMPRESSION_RATIO=0 keeps the loop."""
    with mock.patch.object(config_loop_guards, "HALLUCINATION_COMPRESSION_RATIO", 0.0):
        assert [seg["text"] for seg in _processed([_seg(0.0, _LOOP)])] == [_LOOP]


def test_the_drop_logs_the_ratio_not_the_text(caplog):
    """One INFO line per dropped loop, with no transcript text in it."""
    with caplog.at_level(logging.INFO):
        _processed([_seg(0.0, _LOOP)])
    messages = [record.getMessage() for record in caplog.records if "looping segment" in record.getMessage()]
    assert len(messages) == 1
    assert "Oh, I have" not in messages[0]


def test_empty_text_has_a_ratio_of_zero():
    """No text, no division by zero."""
    assert post_processing.compression_ratio("") == 0.0


_RATIO_CASES = [(None, 4.0), ("2.4", 2.4), ("2", 2.0), ("0", 0.0), ("0.5", 4.0), ("1.9", 4.0), ("-1", 4.0), ("many", 4.0)]


@pytest.mark.parametrize(("raw", "expected"), _RATIO_CASES)
def test_the_ratio_setting_parses(raw, expected):
    """0 turns it off; values between 0 and 2, negative or unparsable fall back to 4.0."""
    env = {key: value for key, value in os.environ.items() if key != "HALLUCINATION_COMPRESSION_RATIO"}
    if raw is not None:
        env["HALLUCINATION_COMPRESSION_RATIO"] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        assert importlib.reload(config_loop_guards).HALLUCINATION_COMPRESSION_RATIO == pytest.approx(expected)


def test_identical_segments_sharing_a_start_collapse_below_the_threshold():
    """Two copies at one start are one decode written twice; two at different starts are dialogue."""
    with mock.patch("modules.core.config.HALLUCINATION_REPETITION_THRESHOLD", 3):
        kept = _processed([_seg(5.0, "You love her."), _seg(5.0, "You love her."), _seg(8.0, "No!"), _seg(9.0, "No!")])
    assert [(seg["start"], seg["text"]) for seg in kept] == [(5.0, "You love her."), (8.0, "No!"), (9.0, "No!")]


def test_the_layout_drops_a_stack_of_identical_cues():
    """A loop split by character share: identical cues milliseconds apart leave one cue."""
    stacked = [{"start": 3524.119 + i * 0.007, "end": 3524.2 + i * 0.007, "text": "you love her, you love her"} for i in range(14)]
    later = {"start": 3530.0, "end": 3531.0, "text": "you love her, you love her"}
    cues = subtitle_layout.lay_out(stacked + [later], max_line_width=42, max_lines=2)
    assert [round(cue["start"], 3) for cue in cues] == [3524.119, 3530.0]


@pytest.mark.parametrize(("beams", "ngram", "expected"), [(1, 3, (1.15, None)), (5, 3, (None, 3)), (5, 0, (None, None))])
def test_each_decoding_mode_gets_its_own_loop_guard(beams, ngram, expected):
    """Greedy gets the penalty; beam search gets no_repeat_ngram_size when one is set, never the penalty."""
    gen_config = SimpleNamespace(num_beams=beams)
    with mock.patch.object(config_intel, "INTEL_BEAM_NO_REPEAT_NGRAM_SIZE", ngram):
        intel_beam.apply_loop_guard(gen_config, 1.15)
    assert (getattr(gen_config, "repetition_penalty", None), getattr(gen_config, "no_repeat_ngram_size", None)) == expected


_NGRAM_CASES = [(None, 0), ("0", 0), ("1", 0), ("2", 0), ("3", 3), ("5", 5), ("20", 20), ("3.9", 0), ("21", 0), ("-2", 0), ("x", 0)]


@pytest.mark.parametrize(("raw", "expected"), _NGRAM_CASES)
def test_the_ngram_setting_parses(raw, expected):
    """0 or a whole 3-20 is taken; 1, 2, fractions and anything else leave it unset."""
    env = {key: value for key, value in os.environ.items() if key != "INTEL_BEAM_NO_REPEAT_NGRAM_SIZE"}
    if raw is not None:
        env["INTEL_BEAM_NO_REPEAT_NGRAM_SIZE"] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        assert importlib.reload(config_intel).INTEL_BEAM_NO_REPEAT_NGRAM_SIZE == expected


def test_the_layout_keeps_different_symbol_cues_and_different_speakers():
    """Symbol-only cues compare as written, and the same words from two speakers are two cues."""
    cues = subtitle_layout.lay_out(
        [
            {"start": 10.0, "end": 11.0, "text": "♪"},
            {"start": 10.05, "end": 11.0, "text": "♫"},
            {"start": 20.0, "end": 21.0, "text": "No way.", "speaker": "SPEAKER_00"},
            {"start": 20.05, "end": 21.0, "text": "No way.", "speaker": "SPEAKER_01"},
        ],
        max_line_width=42,
        max_lines=1,
    )
    assert len(cues) == 4
