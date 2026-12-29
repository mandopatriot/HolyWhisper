"""fw_flat_redecode: FASTER-WHISPER's lowercase streams decoded again, segments streamed one at a time."""

import contextlib
import importlib
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import fw_flat_redecode as fw
from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine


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


STREAM = [
    Segment(0.0, 2.0, "Municipal harbour."),
    Segment(2.0, 5.0, "every old boat needs paint"),
    Segment(5.0, 8.0, "you lent me that cup"),
    Segment(8.0, 11.0, "marta why have you stopped"),
    Segment(11.0, 12.0, "Why?"),
]
GOOD = [
    Segment(0.0, 2.0, "Municipal harbour."),
    Segment(2.0, 4.0, "Every old boat needs paint."),
    Segment(4.0, 6.0, "You lent me that, cup."),
    Segment(6.0, 9.0, "Marta, why have you stopped?"),
]


def _redecoder(result, calls):
    def redecode(start, end):
        calls.append((start, end))
        return result

    return redecode


def test_an_accepted_redecode_replaces_the_stream_and_keeps_the_rest():
    """The stream (with the line before it) is replaced by the accepted re-decode; the rest is kept."""
    calls = []
    out = list(fw.repaired(iter(STREAM), _redecoder(GOOD, calls)))
    assert [s.text for s in out] == [s.text for s in GOOD] + ["Why?"]
    assert calls == [(0.0, 11.0)]


@pytest.mark.parametrize(
    "new",
    [
        [Segment(0.0, 11.0, "every old boat needs paint you lent me that cup marta why have you stopped")],
        [Segment(0.0, 11.0, "Every old boat needs paint. You lent me that, cup. Marta, why have you stopped? And then a whole lot more.")],
        [],
    ],
    ids=["still-lowercase", "more-than-20-percent-added", "nothing"],
)
def test_a_worse_redecode_keeps_the_original(new):
    """Still lowercase, too many added words, or nothing: the original stays."""
    out = list(fw.repaired(iter(STREAM), _redecoder(new, [])))
    assert out == STREAM


@pytest.mark.parametrize(
    ("new", "reason"),
    [
        ([s.text.lower().rstrip(".") for s in GOOD[:3]], "no capitals or no punctuation, only 70.6% of the words kept"),
        (["Municipal harbour. Every old boat needs paint."], "only 41.2% of the words kept"),
        ([*(s.text for s in GOOD), "Why?", "Why?", "Why?"], "a line more than 2 times"),
        ([*(s.text for s in GOOD), "What's that?", "I don't."], "the style text repeated, 23.5% more words"),
        ([*(s.text for s in GOOD), "And then a whole lot more."], "35.3% more words"),
        ([], "nothing came back"),
    ],
)
def test_the_log_names_the_test_that_refused_a_redecode(new, reason, caplog):
    """The stretch's time and each failed test are logged, and no word of the old or the new lines."""
    with caplog.at_level("INFO"):
        list(fw.repaired(iter(STREAM), _redecoder([Segment(0.0, 1.0, text) for text in new], [])))
    assert caplog.messages == [f"[FW] Kept a lowercase stream at 0.0-11.0 s (the re-decode didn't pass: {reason})."]


TIMED = [
    STREAM[0],
    Segment(2.0, 5.0, " every old boat needs paint", [Word(2.0, 2.5, " every"), Word(2.5, 5.0, " old")]),
    Segment(5.0, 8.0, " you lent me that cup", [Word(5.0, 6.0, " you")]),
    Segment(8.0, 11.0, " marta why have you stopped", [Word(8.0, 9.0, " marta")]),
    STREAM[4],
]


@pytest.mark.parametrize(
    ("new", "reason"),
    [
        ([*(s.text for s in GOOD), "And then a whole lot more."], "35.3% more words, no word times"),
        ([" ".join(s.text for s in GOOD).replace("cup", "cap")], "one segment for the whole stretch, no word times"),
        ([s.text for s in GOOD], "no word times"),
    ],
)
def test_with_keep_words_a_refused_redecode_gives_its_capitals(caplog, new, reason):
    """The words and times of the first decode stay, misheard and added words don't come in, and the log says why."""
    with caplog.at_level("INFO"):
        out = list(fw.repaired(iter(TIMED), _redecoder([Segment(0.0, 11.0, text) for text in new], []), keep_words=True))
    assert [re.findall("[a-z]+", s.text.lower()) for s in out] == [re.findall("[a-z]+", s.text.lower()) for s in TIMED]
    assert [(s.start, s.end) for s in out] == [(s.start, s.end) for s in TIMED]
    assert out[1].text == " Every old boat needs paint." and out[3].text.endswith("why have you stopped?")
    assert out[1].words == [Word(2.0, 2.5, " Every"), Word(2.5, 5.0, " old")]
    assert caplog.messages == [
        f"[FW] Kept the words of a lowercase stream at 0.0-11.0 s, with the re-decode's capitals and punctuation ({reason})."
    ]


@pytest.mark.parametrize(
    "new",
    [
        [s.text.lower() for s in GOOD],
        ["Completely different. Nothing said here, really."],
        [*(s.text for s in GOOD), "Why?", "Why?", "Why?"],
        [*(s.text for s in GOOD), "What's that? I don't know, sir!"],
        [],
    ],
    ids=["still-lowercase", "other-words", "a-loop", "the-style-text", "nothing"],
)
def test_with_keep_words_a_useless_redecode_still_changes_nothing(new):
    """Without capitals, with other words, a loop or the style text, there's nothing to take from it."""
    assert list(fw.repaired(iter(TIMED), _redecoder([Segment(0.0, 11.0, text) for text in new], []), keep_words=True)) == TIMED


def test_with_keep_words_an_accepted_redecode_replaces_the_stream_as_before():
    """The setting only changes what happens to a re-decode that doesn't pass."""
    assert [s.text for s in fw.repaired(iter(STREAM), _redecoder(GOOD, []), keep_words=True)] == [s.text for s in GOOD] + ["Why?"]


def test_a_failed_redecode_keeps_the_original(caplog):
    """A re-decode that raises leaves the stream as it was, and the log says where."""

    def broken(_start, _end):
        raise RuntimeError("model gone")

    assert list(fw.repaired(iter(STREAM), broken)) == STREAM
    assert caplog.messages == ["[FW] Kept a lowercase stream at 0.0-11.0 s (the re-decode failed: model gone)."]


@pytest.mark.parametrize("error", [OSError("ffmpeg failed"), ImportError("no vad module")])
def test_an_audio_read_that_fails_keeps_the_original(error):
    """A span the re-decode can't read (ffmpeg, a missing module) leaves the stream as it was."""

    def broken(_start, _end):
        raise error

    assert list(fw.repaired(iter(STREAM), broken)) == STREAM


def test_a_stream_across_two_decoded_clips_is_kept():
    """With clip_timestamps, the gap between clips was left out on purpose: no re-decode across it."""
    calls = []
    assert list(fw.repaired(iter(STREAM), _redecoder(GOOD, calls), ((0.0, 6.0), (7.0, 12.0)))) == STREAM
    assert not calls
    assert [s.text for s in fw.repaired(iter(STREAM), _redecoder(GOOD, calls), ((0.0, 12.0),))][:3] == [s.text for s in GOOD][:3]


def test_clip_timestamps_are_read_from_either_form():
    """faster-whisper takes a list of seconds or a comma-separated string."""
    assert fw.clip_spans({"clip_timestamps": [0, 6, 7, 12]}) == ((0.0, 6.0), (7.0, 12.0))
    assert fw.clip_spans({"clip_timestamps": "0,6"}) == ((0.0, 6.0),)


def test_numbers_alone_are_not_a_stream():
    """Three digit-only words don't make a lowercase segment."""
    calls = []
    digits = [Segment(0.0, 2.0, "Count."), *(Segment(2.0 + k, 3.0 + k, "1 2 3 4") for k in range(4)), Segment(6.0, 7.0, "Go.")]
    assert list(fw.repaired(iter(digits), _redecoder(GOOD, calls))) == digits and not calls


def test_a_run_past_the_span_limit_is_let_through_as_it_comes():
    """A lowercase run longer than MAX_SPAN_SEC can't be re-decoded, so it isn't held: segments arrive as read."""
    run = [Segment(10.0 * k, 10.0 * k + 9.0, "and then we went on talking") for k in range(10)]
    seen = []

    def source():
        for segment in run:
            seen.append(segment)
            yield segment

    out = fw.repaired(source(), _redecoder(GOOD, []))
    first = [next(out) for _ in range(6)]
    assert first == run[:6] and len(seen) <= 7


def test_two_lowercase_segments_are_not_a_stream():
    """Two flat segments are under the trigger: nothing is re-decoded."""
    calls = []
    short = STREAM[:3] + STREAM[4:]
    assert list(fw.repaired(iter(short), _redecoder(GOOD, calls))) == short
    assert not calls


def test_segments_stream_with_at_most_one_held_back():
    """A caller that stops early (a paused decode) got every segment it was handed, one segment late at most."""
    plain = [Segment(float(k), k + 1.0, f"Line {k}.") for k in range(5)]
    seen = []

    def source():
        for segment in plain:
            seen.append(segment)
            yield segment

    out = fw.repaired(source(), _redecoder(GOOD, []))
    assert next(out) is plain[0] and len(seen) == 2


def test_times_and_words_are_moved_by_the_clip_start():
    """A re-decoded segment and its words move from clip time to file time."""
    moved = fw._shifted(Segment(1.0, 2.0, "Hi.", [Word(1.0, 1.5, " Hi.")]), 20.0)
    assert (moved.start, moved.end, moved.words[0].start, moved.words[0].end) == (21.0, 22.0, 21.0, 21.5)


def test_wrap_needs_the_switch_and_a_path(monkeypatch):
    """Off, or given samples instead of a path: the engine result comes back untouched."""
    result = (iter(STREAM), SimpleNamespace(language="en", language_probability=0.99))
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", False)
    assert fw.wrap(None, "/a.wav", result, {"language": "en"}) is result
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", True)
    assert fw.wrap(None, object(), result, {"language": "en"}) is result
    assert fw.wrap(None, "/a.wav", result, {"language": "en"}) is not result


@pytest.mark.parametrize(
    ("requested", "detected", "probability", "language"),
    [("fr", "en", 0.99, "fr"), (None, "en", 0.9, "en"), (None, "en", 0.5, "en"), (None, "en", 0.49, None), (None, None, 0.0, None)],
)
def test_an_auto_language_request_uses_the_detected_language_when_sure(requested, detected, probability, language):
    """faster-whisper reports its detection before the segments are read; below 0.5 the stream is left alone."""
    info = SimpleNamespace(language=detected, language_probability=probability)
    assert fw._language({"language": requested}, info) == language


def test_the_redecode_is_told_the_detected_language(monkeypatch):
    """An auto request's re-decode runs in the detected language, single-language."""
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", True)
    seen = {}

    class Model:
        """Records what the re-decode is told."""

        def transcribe(self, clip, **params):
            """Hand back the good re-decode."""
            seen.update(params)
            return iter(GOOD), None

    reads = []

    def decode(path, start, duration):
        """Record each read: only the re-decoded span, never the whole file."""
        reads.append((path, start, duration))
        return np.zeros(int(16000 * duration), dtype=np.float32)

    monkeypatch.setattr(fw, "_decode_audio", decode)
    info = SimpleNamespace(language="en", language_probability=0.95)
    segments, _ = fw.wrap(Model(), "/a.wav", (iter(STREAM), info), {"language": None, "multilingual": True})
    assert [s.text for s in segments][-1] == "Why?"
    assert seen["language"] == "en" and seen["multilingual"] is False and seen["initial_prompt"] == fw.flat.STYLE_TEXT
    assert reads == [("/a.wav", 0.0, 11.0)]  # the stream with the line before it, and nothing else


def test_the_callers_prompt_is_kept_with_the_style_text(monkeypatch):
    """A request's own prompt (names, context) reaches the re-decode, with the style text after it."""
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", True)
    seen = {}

    class Model:
        """Records what the re-decode is told."""

        def transcribe(self, clip, **params):
            """Hand back the good re-decode."""
            seen.update(params)
            return iter(GOOD), None

    monkeypatch.setattr(fw, "_decode_audio", lambda path, start, duration: np.zeros(16000, dtype=np.float32))
    info = SimpleNamespace(language="en", language_probability=0.95)
    segments, _ = fw.wrap(Model(), "/a.wav", (iter(STREAM), info), {"language": "en", "initial_prompt": "Anna Marta."})
    list(segments)
    assert seen["initial_prompt"] == "Anna Marta. " + fw.flat.STYLE_TEXT


def test_a_stream_is_decoded_again_without_the_longer_search(monkeypatch):
    """FW_EARLY_STOP_SEARCH adds lines to today's. Here they would replace some, so it rests until the last line is read."""
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", True)
    steps = []

    @contextlib.contextmanager
    def rests():
        steps.append("rests")
        yield
        steps.append("goes on")

    def lines(_clip, **_params):
        return (steps.append(line.text) or line for line in GOOD), None

    monkeypatch.setattr(fw.fw_early_stop, "nothing_searched_again", rests)
    monkeypatch.setattr(fw, "_decode_audio", lambda _path, _start, duration: np.zeros(int(16000 * duration), dtype=np.float32))
    info = SimpleNamespace(language="en", language_probability=0.95)
    list(fw.wrap(SimpleNamespace(transcribe=lines), "/a.wav", (iter(STREAM), info), {"language": "en"})[0])
    assert steps == ["rests", *(line.text for line in GOOD), "goes on"]


def test_the_engine_repairs_a_stream_with_the_default_configuration(monkeypatch):
    """FW_FLAT_REDECODE unset: the default is on, and FasterWhisperEngine.transcribe returns the stream repaired.

    The engine tests that compare raw results turn it off (conftest.py); this one keeps the default
    configuration covered end to end through the engine's own transcribe path.
    """
    monkeypatch.delenv("FW_FLAT_REDECODE", raising=False)
    importlib.reload(config_intel)
    assert config_intel.FW_FLAT_REDECODE is True
    calls = []

    class Model:
        """The first pass gives the lowercase stream; the re-decode gives it back punctuated."""

        def transcribe(self, audio, **params):
            """First the file, then the span."""
            calls.append(audio)
            return (iter(STREAM) if len(calls) == 1 else iter(GOOD)), SimpleNamespace(language="en", language_probability=0.99)

    monkeypatch.setattr(fw, "_decode_audio", lambda path, start, duration: np.zeros(int(16000 * duration), dtype=np.float32))
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine.model = Model()
    segments, _ = engine.transcribe("/a.wav", language="en")
    assert [s.text for s in segments] == [s.text for s in GOOD] + ["Why?"]
    assert calls[0] == "/a.wav" and len(calls) == 2


def test_the_engine_keeps_the_mark_of_the_clips_to_itself(monkeypatch):
    """faster-whisper takes no unknown option, neither for the call nor for the second decode."""
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", True)
    monkeypatch.setattr(fw, "_decode_audio", lambda path, start, duration: np.zeros(16, dtype=np.float32))
    told = []

    class Model:
        """Notes the options of each decode."""

        def transcribe(self, _audio, **params):
            """First the file, then the span."""
            told.append(params)
            return iter(STREAM if len(told) == 1 else GOOD), SimpleNamespace(language="en", language_probability=0.99, duration=60.0)

    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine.model = Model()
    call = {"language": "en", "vad_filter": False, "clip_timestamps": [0.0, 12.0]}
    segments, _ = engine.transcribe("/a.wav", **call, **{fw.ONLY_SILENCE_BETWEEN: True})
    assert [s.text for s in segments] == [s.text for s in GOOD] + ["Why?"]
    assert len(told) == 2 and not any(fw.ONLY_SILENCE_BETWEEN in params for params in told)
