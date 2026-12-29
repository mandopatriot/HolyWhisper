"""fw_flat_redecode on long lowercase runs: English ones are decoded again in pieces, which give them capitals and marks and no words."""

import multiprocessing
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import fw_flat_redecode as fw
from modules.inference.engines import worker_runtime
from modules.inference.pipeline import vad
from modules.inference.runtime import model_segment_processing


@dataclass
class Word:
    """A faster-whisper word."""

    start: float
    end: float
    word: str


@dataclass
class Segment:
    """A faster-whisper segment."""

    start: float
    end: float
    text: str
    words: Optional[List[Word]] = field(default=None)


THINGS = "apples bread cars doors eggs fish gold hats ink jam keys lamps maps nails oil pens quilts rope salt tea".split()


def _talk(start, seconds=10.0, rate=2.0, shift=0):
    """One lowercase segment of ``seconds`` with ``rate`` words in each."""
    words = [THINGS[(k + shift) % len(THINGS)] for k in range(int(seconds * rate))]
    timed = [Word(start + k / rate, start + (k + 1) / rate, f" {word}") for k, word in enumerate(words)]
    return Segment(start, start + seconds, " ".join(words), timed)


def _run(count, start=2.0, step=20.0):
    """``count`` lowercase segments of 10 s, one every ``step`` seconds."""
    return [_talk(start + step * k, shift=k) for k in range(count)]


#: A line, ten lowercase segments with pauses of 10 s between them, a line; and the clips they should be decoded again in.
LONG = [Segment(0.0, 2.0, "We met in town."), *_run(10), Segment(210.0, 211.0, "Why?")]
PIECES = [(2.0, 72.0), (82.0, 152.0), (162.0, 192.0)]


def _good(text):
    """The line as a good re-decode writes it: capital and full stop; a line that has them stays."""
    return text if text.endswith((".", "?")) else f"{text.capitalize()}."


def _wrapped(monkeypatch, source, *, refused=(), missing=(), device="cpu", **params):
    """The engine's segments over ``source``, its info, and the ``(start, end, vad_filter)`` of each clip as they are decoded.

    A clip that starts at a time in ``refused`` comes back with other words. The others mishear one word in each line, and have one
    more line that starts after the clip's end, which Whisper can do. A line that starts at a time in ``missing`` isn't in them.
    """
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", True)
    info = SimpleNamespace(language=params.get("language", "en"), language_probability=0.99, duration=params.pop("duration", 2000.0))
    params = {"language": "en", "vad_filter": True, **params}
    spans, clips, heard = [], [], [segment for segment in source if segment.start not in missing]

    def read(_path, start_offset, duration):
        spans.append((start_offset, start_offset + duration))
        return np.zeros(16, dtype=np.float32)

    def transcribe(_clip, *, vad_filter, **_params):
        start, end = spans[-1]
        clips.append((start, end, vad_filter))
        if start in refused:
            return [Segment(0.0, 5.0, "Something else was said here.")], None
        spoken = [(s.start - start, s.end - start, _good(s.text).replace("eggs", "legs")) for s in heard if start <= s.start < end]
        spoken.append((end - start + 6.0, end - start + 8.0, "Thank you."))
        return (Segment(a, b, text, [Word(a, b, f" {text}")]) for a, b, text in spoken), None

    monkeypatch.setattr("modules.inference.pipeline.vad.decode_audio", read)
    out, info = fw.wrap(SimpleNamespace(transcribe=transcribe), "/a.wav", (iter(source), info), params, device)
    return out, info, clips


def _same(out, source):
    """Whether ``out`` holds the very objects of ``source``."""
    return len(out) == len(source) and all(new is old for new, old in zip(out, source))


def _only_the_look_changed(out, source):
    """The same lines and words at the same times, each written as a sentence, and the words as in their line."""
    assert [(s.start, s.end, s.text) for s in out] == [(s.start, s.end, _good(s.text)) for s in source]
    for new, old in zip(out, source):
        assert [(w.start, w.end) for w in new.words or []] == [(w.start, w.end) for w in old.words or []]
        assert not new.words or "".join(w.word for w in new.words).strip() == new.text


def test_a_long_run_is_decoded_again_in_pieces_and_each_passes_alone(monkeypatch):
    """A piece has at most 45 s of speech and goes through the VAD. A refused one, and the lines around the run, stay the same objects."""
    out, _, clips = _wrapped(monkeypatch, LONG, refused=(82.0,))
    out = list(out)
    assert clips == [(*span, True) for span in PIECES]
    assert _same([out[0], *out[5:9], out[-1]], [LONG[0], *LONG[5:9], LONG[-1]])
    _only_the_look_changed(out[1:5] + out[9:-1], LONG[1:5] + LONG[9:-1])


@pytest.mark.parametrize("switch, device", [(None, "cuda"), (False, "cpu")], ids=["on-a-card", "switched-off"])
def test_without_the_kept_words_a_long_run_is_let_through_as_before(monkeypatch, switch, device):
    """On a card, or with FLAT_REDECODE_KEEP_WORDS=false, no clip more is decoded."""
    monkeypatch.setattr(config_intel, "FLAT_REDECODE_KEEP_WORDS", switch)
    for source in (LONG, [LONG[0], _talk(2.0), LONG[-1]]):
        out, _, clips = _wrapped(monkeypatch, source, device=device)
        assert _same(list(out), source) and not clips


def test_a_piece_that_fails_leaves_its_lines(monkeypatch, caplog):
    """The model raises on the second piece: the rest of the run still gets its capitals."""
    out, _, _ = _wrapped(monkeypatch, LONG)
    read = vad.decode_audio

    def broken(path, start_offset, duration):
        if start_offset == PIECES[1][0]:
            raise RuntimeError("no memory")
        return read(path, start_offset, duration)

    monkeypatch.setattr(vad, "decode_audio", broken)
    out = list(out)
    assert _same(out[5:9], LONG[5:9]) and "the re-decode failed: no memory" in caplog.text
    _only_the_look_changed(out[1:5] + out[9:-1], LONG[1:5] + LONG[9:-1])


def test_a_short_run_is_decoded_again_as_before(monkeypatch):
    """Three segments within 45 s: one clip with the line before them, without the VAD, not counted on the limit. A good one replaces
    them."""
    source = [LONG[0], *_run(3, step=10.0), LONG[-1]]
    out, _, clips = _wrapped(monkeypatch, source, duration=0.0)
    assert [s.text for s in out][:4] == [_good(s.text).replace("eggs", "legs") for s in source[:4]] and clips == [(0.0, 32.0, False)]


@pytest.mark.parametrize(
    ("run", "decoded"),
    [
        ([_talk(2.0)], True),
        ([_talk(2.0, seconds=9.5)], False),
        ([_talk(2.0, seconds=5.0), _talk(60.0, seconds=5.0)], True),
        ([_talk(2.0, seconds=20.0, rate=1.5)], False),
        ([_talk(2.0, seconds=46.0)], False),
        ([_talk(2.0, seconds=3.0), _talk(5.0, seconds=44.0)], True),
        ([Segment(2.0, 12.0, _talk(2.0).text)], True),
        ([Segment(2.0, 48.0, _talk(2.0, seconds=46.0).text)], False),
    ],
    ids=["10-s", "under-10-s", "two-of-5-s", "slow-as-a-song", "over-45-s", "short-before-long", "no-words", "no-words-over-45-s"],
)
def test_one_or_two_segments_are_a_long_run_with_10_s_of_talk(monkeypatch, run, decoded):
    """Only the speech counts, not the pauses; without word times it's the segment's whole length. One too long for a piece stays."""
    source = [LONG[0], *run, LONG[-1]]
    out, _, clips = _wrapped(monkeypatch, source)
    out = list(out)
    assert bool(clips) is decoded
    assert [s.text for s in out] == [_good(s.text) for s in source] if decoded else _same(out, source)


@pytest.mark.parametrize("params", [{"language": "de"}, {"vad_filter": False}, {"clip_timestamps": [0.0, 220.0]}], ids=str)
def test_other_languages_and_calls_without_the_vad_stay_as_they_are(monkeypatch, params):
    """The style text is English, and without the VAD a piece would hold every pause: there a long run is let through as before."""
    for source in (LONG, [LONG[0], _talk(2.0), LONG[-1]]):
        out, _, clips = _wrapped(monkeypatch, source, **params)
        assert _same(list(out), source) and not clips


def test_a_file_in_lowercase_from_start_to_end_stops_at_the_limit(monkeypatch):
    """The pieces hold at most 15% of the file; the rest goes out as it is."""
    film = _run(100, start=0.0, step=10.0)
    out, _, clips = _wrapped(monkeypatch, film, duration=1000.0)
    assert _same(list(out)[12:], film[12:]) and clips == [(0.0, 40.0, True), (40.0, 80.0, True), (80.0, 120.0, True)]


#: The speech of LONG as the detector passes it on: each segment a clip of its own, nothing but silence between two of them.
SPEECH = {"vad_filter": False, "clip_timestamps": [time for segment in LONG for time in (segment.start, segment.end)]}


def test_clips_with_only_silence_between_them_are_repaired_as_a_whole_file(monkeypatch):
    """The rest of a paused decode, and a file in one language decoded by its speech: the same clips again, the same lines."""
    out, _, clips = _wrapped(monkeypatch, LONG, **SPEECH, **{fw.ONLY_SILENCE_BETWEEN: True})
    _only_the_look_changed(list(out), LONG)
    assert [clip[:2] for clip in clips] == PIECES and all(vad_filter for *_, vad_filter in clips)


def _by_clips(rate=2.0):
    """Three lowercase lines of 4 s between two others, and the call that decodes each as a clip of its own."""
    lines = [_talk(4.0 + 8.0 * k, seconds=4.0, rate=rate, shift=k) for k in range(3)]
    source = [LONG[0], *lines, Segment(40.0, 41.0, "Why?")]
    clips = [time for segment in source for time in (segment.start, segment.end)]
    return source, {"vad_filter": False, "clip_timestamps": clips, fw.ONLY_SILENCE_BETWEEN: True}


def test_a_short_run_over_several_such_clips_only_takes_the_look(monkeypatch):
    """The second decode leaves the middle line out and has one more. Neither changes a line, and the VAD takes its pauses out."""
    source, call = _by_clips()
    out, _, clips = _wrapped(monkeypatch, source, missing=(12.0,), **call)
    out = list(out)
    assert [(s.start, s.end) for s in out] == [(s.start, s.end) for s in source]
    assert [s.text.lower().replace(".", "") for s in out[1:4]] == [s.text for s in source[1:4]]
    assert out[1].text.startswith("Apples") and out[3].text.startswith("Cars")
    assert clips == [(4.0, 24.0, True)]


@pytest.mark.parametrize(
    ("rate", "params"),
    [(2.0, {fw.ONLY_SILENCE_BETWEEN: False}), (2.0, {"device": "cuda"}), (2.0, {"language": "de"}), (1.5, {})],
    ids=["another-language-between", "card", "german", "slow"],
)
def test_other_short_runs_over_several_clips_stay_as_they_are(monkeypatch, rate, params):
    """Another language may have been taken out between two clips. On a card only a run inside one clip is decoded again."""
    source, call = _by_clips(rate)
    out, _, clips = _wrapped(monkeypatch, source, **{**call, **params})
    assert _same(list(out), source) and not clips


@pytest.mark.parametrize(("begins", "pieces"), [(0.0, 3), (600.0, 1)])
def test_after_a_pause_the_limit_counts_what_is_left(monkeypatch, begins, pieces):
    """15% of 1,000 s hold three pieces of 40 s. Of the last 400 s it's 60 s, one piece."""
    film = _run(40, start=begins, step=10.0)
    told = {"vad_filter": False, "clip_timestamps": [begins, 1000.0], fw.ONLY_SILENCE_BETWEEN: True}
    out, _, clips = _wrapped(monkeypatch, film, duration=1000.0, **told)
    assert len(list(out)) == len(film) and len(clips) == pieces


def test_one_full_piece_fits_in_a_file_of_two_minutes(monkeypatch):
    """15% of it are 18 s, less than any piece of a long run has. With the floor of 45 s one piece is repaired, the rest stays."""
    short = _run(11, start=0.0, step=10.0)
    out, _, clips = _wrapped(monkeypatch, short, duration=120.0)
    assert _same(list(out)[4:], short[4:]) and clips == [(0.0, 40.0, True)]


def test_a_pause_between_two_pieces_waits_for_no_other_clip(monkeypatch):
    """The decode stops at the segment in hand; what the resume starts from is that segment's end."""
    segments, info, clips = _wrapped(monkeypatch, LONG)
    asked = iter([False] * 4 + [True])
    kept, paused = model_segment_processing.consume_until_pause(segments, info, "transcribe", pause_pending=lambda: next(asked))
    assert paused and len(kept) == 5 and len(clips) == 1 and kept[-1]["end"] == 72.0


def test_a_worker_asked_to_stop_decodes_no_other_piece(monkeypatch):
    """Nothing goes out while the next piece's lines gather, so the worker looks for the parent's cancel itself, before it decodes them."""
    parent, child = multiprocessing.Pipe()
    monkeypatch.setitem(vars(worker_runtime)["_STREAM"], "conn", child)
    segments, _, clips = _wrapped(monkeypatch, LONG)
    out = [next(segments) for _ in range(5)]
    parent.send({"control": "cancel"})
    with pytest.raises(worker_runtime.CancelledByParent):
        out.extend(segments)
    assert len(out) == 5 and len(clips) == 1


def test_a_worker_asked_to_stop_while_the_lines_gather_stops_at_the_next_one(monkeypatch):
    """The parent waits 30 s for the end of the stream, then it ends the worker, and the model has to load again. A slow processor
    needs longer for the 45 s of speech in a piece."""
    parent, child = multiprocessing.Pipe()
    monkeypatch.setitem(vars(worker_runtime)["_STREAM"], "conn", child)
    decoded = []

    def lines():
        for segment in LONG:
            decoded.append(segment)
            if segment is LONG[2]:
                parent.send({"control": "cancel"})
            yield segment

    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", True)
    info = SimpleNamespace(language="en", language_probability=0.99, duration=2000.0)
    segments, _ = fw.wrap(None, "/a.wav", (lines(), info), {"language": "en", "vad_filter": True}, "cpu")
    with pytest.raises(worker_runtime.CancelledByParent):
        list(segments)
    assert decoded == LONG[:3]
