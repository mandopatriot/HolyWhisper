"""intel_hole_redecode: a stretch of kept speech with next to no words, decoded again as its own clip."""

from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import intel_beam
from modules.inference.engines import intel_hole_redecode as hole
from modules.inference.engines import intel_loop_redecode as loop

RATE = 16000


def _chunk(start, end, text):
    return SimpleNamespace(start_ts=start, end_ts=end, text=text)


def _audio(seconds, silent=()):
    """``seconds`` of non-zero audio, zeroed over each ``(start, end)`` in ``silent`` (the mask)."""
    audio = np.full(int(seconds * RATE), 0.1, dtype=np.float32)
    for start, end in silent:
        first, last = int(start * RATE), int(end * RATE)
        audio[first:last] = 0.0
    return audio


TALK = [_chunk(0.0, 3.0, "Here. You hungry?"), _chunk(35.0, 38.0, "I mean, how do we get out of here?")]
FOUND = [_chunk(0.0, 3.0, "So, how are you doing? You okay?"), _chunk(3.5, 6.0, "What is this? It's a bunker.")]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_HOLE_REDECODE", True)
    monkeypatch.setattr(config_intel, "INTEL_LOOP_REDECODE", True)
    monkeypatch.setattr(config_intel, "INTEL_FLAT_REDECODE", True)


def _engine(monkeypatch, chunks):
    calls = []

    def fake(_engine, audio, gen_config):
        calls.append((len(audio) / RATE, gen_config.hotwords))
        return SimpleNamespace(chunks=chunks, words=None, language="en")

    monkeypatch.setattr(intel_beam, "generate", fake)
    return calls


def _config(language="<|en|>"):
    return SimpleNamespace(hotwords=None, language=language)


def test_a_gap_over_kept_audio_is_a_hole():
    """The 32 s between the two lines is all kept audio; the 2 s at the end is too short."""
    assert hole.holes(TALK, _audio(40)) == [(1, 1, 3.0, 35.0)]


def test_a_gap_over_masked_audio_is_no_hole():
    """Zeros (the speech mask) leave less than 8 s of kept audio in the gap."""
    assert not hole.holes(TALK, _audio(40, [(5.0, 30.0)]))


def test_a_long_segment_with_one_short_line_joins_the_gaps_around_it():
    """The made-up line over the lost dialogue (Cloverfield 0:20:16) and the gap after it are one stretch."""
    chunks = [TALK[0], _chunk(4.0, 34.0, "I love the girls on my head."), TALK[1]]
    assert hole.holes(chunks, _audio(40)) == [(1, 2, 3.0, 35.0)]


def test_a_well_filled_stretch_is_no_hole():
    chunks = [_chunk(float(k), k + 1.0, "One more line of talk.") for k in range(40)]
    assert not hole.holes(chunks, _audio(40))


def test_an_open_last_segment_runs_to_the_chunk_end():
    """GenAI's open end (-1) on a long line of words: nothing left after it."""
    chunks = [_chunk(0.0, -1, " ".join(["word"] * 20))]
    assert not hole.holes(chunks, _audio(20))


def test_an_open_end_in_the_middle_runs_to_the_next_line():
    """A loop left without an end, with well filled lines after it: no stretch, so those lines aren't decoded and written a second time."""
    after = [_chunk(float(k), k + 1.0, "One more line of talk.") for k in range(3, 40)]
    assert not hole.holes([_chunk(0.0, -1, "Boom! " * 4), *after], _audio(40))


def test_the_gap_after_an_open_end_is_still_a_hole():
    """Next to no words from the open line to the next one: that part is decoded again, and only that part."""
    after = [_chunk(float(k), k + 1.0, "One more line of talk.") for k in range(20, 40)]
    assert hole.holes([_chunk(0.0, -1, "Boom!"), *after], _audio(40)) == [(0, 1, 0.0, 20.0)]


@pytest.mark.parametrize(
    ("new", "old", "expected"),
    [
        (FOUND, [], True),
        ([_chunk(0.0, 2.0, "Thank you.")], [], False),
        (FOUND, [_chunk(0.0, 2.0, "I love the girls on my head.")], False),
        (FOUND * 3, [], False),
        ([_chunk(0.0, 4.0, "Yes. What's that? I don't know, sir!")], [], False),
    ],
    ids=["words", "too-few", "not-twice", "repeats", "echo"],
)
def test_the_re_decode_goes_in_only_with_real_new_words(new, old, expected):
    assert hole.accepted(new, old) is expected


def test_a_hole_is_decoded_again_and_put_in_place(monkeypatch):
    calls = _engine(monkeypatch, FOUND)
    result = SimpleNamespace(chunks=list(TALK), words=None, language="en")
    out = hole.repair(object(), _audio(40), _config(), result, masked=True)
    assert [c.text for c in out.chunks] == [TALK[0].text, *(c.text for c in FOUND), TALK[1].text]
    assert [c.start_ts for c in out.chunks[1:3]] == [3.0, 6.5]
    assert calls[0][0] == pytest.approx(32.0)


@pytest.mark.parametrize(("masked", "setting", "language"), [(False, True, "<|en|>"), (True, False, "<|en|>"), (True, True, None)])
def test_nothing_is_decoded_again_without_the_mask_the_setting_or_a_language(monkeypatch, masked, setting, language):
    """Unmasked audio may rightly hold music in a gap; an auto-detected first chunk waits for its language."""
    monkeypatch.setattr(config_intel, "INTEL_HOLE_REDECODE", setting)
    calls = _engine(monkeypatch, FOUND)
    result = SimpleNamespace(chunks=list(TALK), words=None, language="en")
    assert hole.repair(object(), _audio(40), _config(language), result, masked) is result
    assert not calls


@pytest.mark.parametrize("language", sorted(hole.UNSPACED))
def test_a_language_without_spaces_is_left_alone(monkeypatch, language):
    """A whole sentence there counts as one word, so forty good lines would be one sparse stretch."""
    chunks = [_chunk(k * 3.5, k * 3.5 + 3.0, "今日はとてもいい天気ですね") for k in range(40)]
    assert hole.holes(chunks, _audio(140)) == [(0, 40, 0.0, 140.0)]
    calls = _engine(monkeypatch, FOUND)
    result = SimpleNamespace(chunks=chunks, words=None, language=language)
    assert hole.repair(object(), _audio(140), _config(f"<|{language}|>"), result, masked=True) is result
    assert not calls


def test_redecoded_runs_the_hole_pass_only_on_masked_audio(monkeypatch):
    calls = _engine(monkeypatch, FOUND)
    result = SimpleNamespace(chunks=list(TALK), words=None, language="en")
    assert len(loop.redecoded(object(), _audio(40), _config(), result, masked=True).chunks) == 4
    assert len(loop.redecoded(object(), _audio(40), _config(), result).chunks) == 2
    assert len(calls) == 1


def test_a_gap_shorter_than_a_frame_counts_no_kept_audio():
    """Under half a second there's no whole frame: 0 s kept, and no error."""
    assert hole.kept_seconds(_audio(1), 0.2, 0.5) == 0.0
    assert not hole.holes([_chunk(0.0, 0.7, "Hi."), _chunk(1.0, 9.0, "One two three four five six")], _audio(9.2))
