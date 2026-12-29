"""fw_flat_redecode with faster-whisper's own segments, whose times are numpy's, and with a fault in the checks of a re-decode."""

import functools
import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from modules.inference.engines import fw_flat_redecode as fw
from modules.inference.engines import intel_flat_redecode as flat
from modules.inference.engines import worker_runtime


@dataclass
class Word:
    """faster-whisper's word, for where the library isn't installed."""

    start: float
    end: float
    word: str
    probability: float


@dataclass
class Segment:
    """faster-whisper's segment, for where the library isn't installed."""

    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: list
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float
    words: Any
    temperature: float


def _types():
    """The library's own segment and word, else the two above, which have the same fields."""
    try:
        library = importlib.import_module("faster_whisper.transcribe")
        return library.Segment, library.Word
    except (ImportError, AttributeError):
        return Segment, Word


SEGMENT, WORD = _types()


def _segment(start, end, text):
    """A segment as faster-whisper hands it over: its type, its words, times of numpy."""
    said = text.split()
    at = np.linspace(start, end, len(said) + 1)
    words = [WORD(start=at[k], end=at[k + 1], word=f" {word}", probability=np.float64(0.9)) for k, word in enumerate(said)]
    rest = {"tokens": [], "avg_logprob": -0.2, "compression_ratio": 1.2, "no_speech_prob": 0.0, "temperature": 0.0}
    return SEGMENT(id=0, seek=0, start=np.float64(start), end=np.float64(end), text=f" {text}", words=words, **rest)


BEFORE, AFTER = _segment(0.0, 2.0, "Municipal harbour."), _segment(12.0, 13.0, "Why?")
STREAM = [
    _segment(2.0, 5.0, "every old boat needs paint"),
    _segment(5.0, 8.0, "you lent me that cup"),
    _segment(8.0, 11.0, "marta why have you stopped"),
]
WHOLE = [BEFORE, *STREAM, AFTER]
ONE_LINE = "Municipal harbour. Every old boat needs paint. You lent me that cup. Marta, why have you stopped?"
LONG_LINE = "needs more paint than the last one had before it came to us"
#: How the stream is decoded again: in one go (_Run), or with pieces for long runs allowed (_LongRun).
WAYS = pytest.mark.parametrize("limit", [None, 100.0], ids=["short-runs", "long-runs"])


def _repaired(source, new, limit=None):
    """The lines that come out, and how often a stretch was decoded again to ``new``."""
    calls = []

    def redecode(start, end, piece=False):
        calls.append((start, end, piece))
        return new

    return list(fw.repaired(iter(source), redecode, keep_words=True, limit=limit)), calls


def _same(out, source):
    """Whether ``out`` holds the very objects of ``source``, each once and in their order."""
    return len(out) == len(source) and all(new is old for new, old in zip(out, source))


@WAYS
def test_one_line_for_a_whole_stretch_is_refused_with_numpys_times_too(limit):
    """The re-decode is one segment, so the words and times stay and only take its capitals and marks."""
    out, calls = _repaired(WHOLE, [_segment(0.0, 11.0, ONE_LINE)], limit)
    assert len(calls) == 1 and [(s.start, s.end) for s in out] == [(s.start, s.end) for s in WHOLE]
    assert [s.text.strip() for s in out[1:4]] == ["Every old boat needs paint.", "You lent me that cup.", "Marta, why have you stopped?"]


def test_whether_the_lines_were_lost_is_a_plain_yes_or_no():
    """numpy's own bool can't multiply a list, which ended a job."""
    assert flat.lost_its_lines(STREAM[:1], STREAM[-1].end - BEFORE.start, STREAM) is True
    assert flat.lost_its_lines(STREAM[:1], STREAM[0].end - BEFORE.start, STREAM) is False


@WAYS
@pytest.mark.parametrize("source", [WHOLE, WHOLE[:-1]], ids=["in-the-middle", "at-the-end"])
@pytest.mark.parametrize("error", [TypeError, IndexError, ZeroDivisionError, AttributeError, ValueError])
def test_a_fault_in_the_checks_leaves_every_line_once(monkeypatch, caplog, limit, source, error):
    """The job goes on, no line is gone or there twice, and the log has the kind of the fault but none of the text."""

    def faulty(*_args):
        raise error("every old boat")

    monkeypatch.setattr(flat, "refusals", faulty)
    out, calls = _repaired(source, [_segment(0.0, 11.0, ONE_LINE)], limit)
    assert _same(out, source) and len(calls) == 1
    assert caplog.messages == [f"[FW] Kept the lines at 0.0-11.0 s (checking their re-decode failed: {error.__name__})."]


def test_a_fault_in_one_piece_of_a_long_run_leaves_the_other_pieces(monkeypatch, caplog):
    """The second piece's check has a fault: its lines stay as they are, the first and the last piece still get their look."""
    lines = [_segment(10.0 * k, 10.0 * k + 10.0, f"every old boat number {k} {LONG_LINE}") for k in range(12)]
    checked, look = [], flat.gives_look

    def gives_look(new, old):
        checked.append(old[0].start)
        if len(checked) == 2:
            raise TypeError("numpy.bool")
        return look(new, old)

    def redecode(start, end, piece=False):
        assert piece
        return [_segment(s.start, s.end, f"{s.text.strip().capitalize()}.") for s in lines if start <= s.start < end]

    monkeypatch.setattr(flat, "gives_look", gives_look)
    out = list(fw.repaired(iter(lines), redecode, keep_words=True, limit=1000.0))
    assert len(checked) == 3 and [(s.start, s.end) for s in out] == [(s.start, s.end) for s in lines]
    kept = [new is old for new, old in zip(out, lines)]
    assert kept == [False] * 4 + [True] * 4 + [False] * 4
    assert "0-80.0 s (checking their re-decode failed: TypeError)" in caplog.text


@WAYS
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, MemoryError])
def test_a_stop_or_a_full_memory_still_goes_through(monkeypatch, limit, error):
    """Only faults of the checks are caught."""

    def stopped(*_args):
        raise error

    monkeypatch.setattr(flat, "refusals", stopped)
    with pytest.raises(error):
        _repaired(WHOLE, [_segment(0.0, 11.0, ONE_LINE)], limit)


def test_a_stop_between_two_pieces_still_goes_through(monkeypatch):
    """A worker's stop is raised before a piece is decoded, outside of the checks."""

    class Stopped(ValueError):
        """Even a stop that is a kind of ValueError."""

    monkeypatch.setattr(fw, "before_next_piece", functools.partial(_raise, Stopped))
    with pytest.raises(Stopped):
        _repaired(WHOLE, [], 100.0)


class Pipe:
    """The parent's side of a worker's stream: it notes how long each look waits, and has asked for a cancel by the look ``cancel_at``."""

    def __init__(self, cancel_at=None):
        self.waits, self.cancel_at = [], cancel_at

    def poll(self, wait):
        """The stream's own look after each one waits 0 as well."""
        self.waits.append(wait)
        return len(self.waits) == self.cancel_at

    def recv(self):
        """What the parent sends."""
        return {"control": "cancel"}


def test_a_held_line_waits_for_nobody(monkeypatch):
    """1,000 lowercase lines would wait 20 s. Only before a piece is decoded a pause gets its moment to arrive."""
    pipe = Pipe()
    monkeypatch.setitem(worker_runtime._STREAM, "conn", pipe)
    lines = [_segment(10.0 * k, 10.0 * k + 10.0, f"every old boat number {k} {LONG_LINE}") for k in range(12)]
    _, calls = _repaired(lines, [], 1000.0)
    assert len(calls) == 3
    assert [wait for wait in pipe.waits if wait] == [worker_runtime._PAUSE_WAIT_SEC] * len(calls)
    assert len(pipe.waits) > 2 * (len(lines) - len(calls))  # every held line still looks


def test_a_cancel_is_still_seen_while_lines_are_held(monkeypatch):
    """The parent ends a worker that doesn't answer for 30 s."""
    pipe = Pipe(cancel_at=4)
    monkeypatch.setitem(worker_runtime._STREAM, "conn", pipe)
    with pytest.raises(worker_runtime.CancelledByParent):
        _repaired(WHOLE, [], 100.0)
    assert not any(pipe.waits)


def _raise(error, *_args, **_options):
    raise error
