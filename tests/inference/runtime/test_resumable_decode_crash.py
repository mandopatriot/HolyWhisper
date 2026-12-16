"""A worker that dies natively in the middle of a word-timestamp decode is resumed, not failed.

Found on an Arc A380 (2026-12-16): OpenVINO GenAI's word-timestamp pass crashed the
INTEL-WHISPER worker (openvino.genai#5262) 13 minutes into a 54-minute episode, every time.
The isolated engine retries only a crash before the first segment, so this one returned HTTP
500 for the whole request. The invariants: segments in hand are kept; the rest is decoded once,
from the last kept end, with word timestamps off for phrases_span() and back on after
it; a timeout, an error the worker reported, or a crash without word timestamps still raises.
"""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import engine_registry
from modules.inference.engines import worker_channel
from modules.inference.runtime import resumable_decode

BOUND = 300.0 + resumable_decode.CHUNK_SPLIT_SLACK_SEC
CALL = {"language": "en", "multilingual": False, "vad_filter": True, "word_timestamps": True}
CRASH = worker_channel.WorkerError("INTEL-WHISPER worker died during 'transcribe' (killed by signal 11)")


@pytest.fixture(autouse=True)
def _quiet_scheduler(monkeypatch):
    """No live transcript or progress writes from these decodes."""
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_update_live_srt_metadata", lambda *a, **k: None)
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_update_segment_progress", lambda *a, **k: None)
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_maybe_log_segment_progress", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def _chunk_length(monkeypatch):
    """The default chunk length, whatever the environment sets, so BOUND holds."""
    monkeypatch.setattr(resumable_decode.config, "INTEL_ASR_CHUNK_DURATION", 300, raising=False)


@pytest.fixture(name="intel")
def fixture_intel(monkeypatch):
    """The configured engine is INTEL-WHISPER, which resumes on a slice."""
    monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", engine_registry.ENGINE_INTEL_WHISPER)


@pytest.fixture(name="slices")
def fixture_slices(monkeypatch, tmp_path):
    """Record each slice as (start, duration), writing a real empty file so removal can happen."""
    made = []

    def extract(path, start, duration):
        target = tmp_path / f"slice-{len(made)}.wav"
        target.write_bytes(b"")
        made.append((start, duration))
        return str(target)

    monkeypatch.setattr(resumable_decode.resume_tail.vad, "extract_slice_to_file", extract)
    return made


def _segment(start, end, text, words=True):
    """A segment; with word timings unless ``words`` is False (a words-off stream)."""
    timed = [{"start": start, "end": end, "word": f" {text}", "probability": 0.9}] if words else None
    return SimpleNamespace(start=start, end=end, text=text, words=timed)


class _Stream:
    """Yields its segments, then raises ``error`` if one is given (a worker dying mid-stream)."""

    def __init__(self, segments, error=None):
        self._segments = list(segments)
        self._error = error
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        """The next segment, then the error, then the end."""
        if self._segments:
            return self._segments.pop(0)
        if self._error is not None:
            raise self._error
        raise StopIteration

    def close(self):
        """Record that the stream was abandoned."""
        self.closed = True


class _Model:
    """An engine that ignores clips (INTEL-WHISPER). Records each call's kwargs."""

    def __init__(self, *streams, duration=3000.0):
        self.streams = list(streams)
        self.calls = []
        self.info = SimpleNamespace(language="en", language_probability=0.9, duration=duration)

    def transcribe(self, path, **kwargs):
        """Hand out the next stream and record the call."""
        self.calls.append(kwargs)
        return self.streams.pop(0), self.info


def _consume(pauses=(), preemption_check=None):
    """The consume settings, with ``pauses`` answered in order."""
    pending = iter(pauses)
    return {
        "task": "transcribe",
        "diarize": False,
        "pause_pending": lambda: next(pending, False),
        "preemption_check": preemption_check or mock.Mock(),
    }


def _decode(model, call=None):
    """Decode ``/f.wav`` whole with no pauses."""
    return resumable_decode.decode(model, "/f.wav", dict(call or CALL), None, consume=_consume())


@pytest.mark.usefixtures("intel")
class TestACrashMidStream:
    """A crash partway through a word-timestamp decode on an engine that resumes on a slice."""

    def test_the_segments_in_hand_are_kept_and_the_rest_decoded_once(self, slices):
        """Nothing before the crash is lost, and nothing after it is decoded twice."""
        model = _Model(
            _Stream([_segment(0.0, 2.0, "a"), _segment(2.0, 4.0, "b")], CRASH),
            _Stream([_segment(0.5, 2.0, "c")]),
            _Stream([_segment(1.0, 2.0, "d")]),
        )
        crashed = model.streams[0]
        results, _ = _decode(model)
        assert [(seg["start"], seg["text"]) for seg in results] == [(0.0, "a"), (2.0, "b"), (4.5, "c"), (4.0 + BOUND + 1.0, "d")]
        assert crashed.closed, "the crashed stream is closed before the resume"

    def test_words_are_off_up_to_the_bound_and_back_on_after_it(self, slices):
        """One bad window costs word timings only up to the bound."""
        model = _Model(_Stream([_segment(0.0, 4.0, "a")], CRASH), _Stream([]), _Stream([]))
        _decode(model)
        assert [call["word_timestamps"] for call in model.calls] == [True, False, True]
        assert slices == [(4.0, BOUND), (4.0 + BOUND, None)], "the words-off slice ends at the bound; the next runs to the end"

    def test_a_crash_before_any_words_is_raised(self, slices):
        """No words seen yet: the isolated engine has already retried this without words, so it is raised."""
        model = _Model(_Stream([], CRASH))
        with pytest.raises(worker_channel.WorkerError):
            _decode(model)
        assert len(model.calls) == 1 and not slices

    def test_a_crash_in_a_words_off_stream_is_raised(self, slices):
        """Segments without words mean the engine's own words-off retry: its crash is not resumed again."""
        model = _Model(_Stream([_segment(0.0, 2.0, "a", words=False)], CRASH))
        with pytest.raises(worker_channel.WorkerError):
            _decode(model)
        assert len(model.calls) == 1

    def test_a_short_file_ends_inside_the_words_off_span(self, slices):
        """A file that ends before the bound takes one words-off pass to its end."""
        model = _Model(_Stream([_segment(0.0, 4.0, "a")], CRASH), _Stream([_segment(0.0, 2.0, "b")]), duration=100.0)
        results, _ = _decode(model)
        assert [seg["text"] for seg in results] == ["a", "b"]
        assert len(model.calls) == 2 and model.calls[1]["word_timestamps"] is False
        assert slices == [(4.0, None)], "nothing lies past the bound, so the slice runs to the end"

    def test_a_pause_inside_the_words_off_span_keeps_its_bound(self, slices):
        """A preemption pause during the words-off pass does not turn words back on early."""
        model = _Model(
            _Stream([_segment(0.0, 4.0, "a")], CRASH),
            _Stream([_segment(0.0, 6.0, "b"), _segment(6.0, 8.0, "never")]),
            _Stream([]),
            _Stream([]),
        )
        resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([False, True]))
        assert [call["word_timestamps"] for call in model.calls] == [True, False, False, True]
        assert slices == [(4.0, BOUND), (10.0, 4.0 + BOUND - 10.0), (4.0 + BOUND, None)]

    def test_a_second_crash_after_the_bound_moves_it(self, slices):
        """Another crash past the bound starts a new words-off span from its own point."""
        later = 4.0 + BOUND
        model = _Model(
            _Stream([_segment(0.0, 4.0, "a")], CRASH),
            _Stream([]),
            _Stream([_segment(0.0, 10.0, "b")], CRASH),
            _Stream([]),
            _Stream([]),
        )
        _decode(model)
        assert [call["word_timestamps"] for call in model.calls] == [True, False, True, False, True]
        assert slices[2:] == [(later + 10.0, BOUND), (later + 10.0 + BOUND, None)]


@pytest.mark.usefixtures("intel")
class TestWhatStillRaises:
    """The errors a resume would not fix are raised as before."""

    @pytest.mark.parametrize(
        "error",
        [worker_channel.WorkerReportedError("decode failed"), worker_channel.WorkerTimeoutError("no answer")],
        ids=["reported", "timeout"],
    )
    def test_an_error_that_is_not_a_crash(self, error, slices):
        """A reported failure or a timeout is not retried."""
        model = _Model(_Stream([_segment(0.0, 2.0, "a")], error))
        with pytest.raises(type(error)):
            _decode(model)
        assert len(model.calls) == 1 and not slices

    def test_a_crash_on_a_call_without_word_timestamps(self, slices):
        """Only a word-timestamp decode is resumed: the crash it is for is in the word pass."""
        model = _Model(_Stream([_segment(0.0, 2.0, "a")], CRASH))
        with pytest.raises(worker_channel.WorkerError):
            _decode(model, {**CALL, "word_timestamps": False})
        assert len(model.calls) == 1

    def test_a_crash_during_the_words_off_pass(self, slices):
        """A crash with words already off is raised, not retried forever."""
        model = _Model(_Stream([_segment(0.0, 4.0, "a")], CRASH), _Stream([_segment(0.0, 1.0, "b")], CRASH))
        with pytest.raises(worker_channel.WorkerError):
            _decode(model)
        assert [call["word_timestamps"] for call in model.calls] == [True, False]


def test_a_clip_engine_splits_its_remaining_clips_at_the_bound(monkeypatch):
    """FASTER-WHISPER decodes clips: the words-off pass gets the clips before the bound, the next those after."""
    monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", engine_registry.ENGINE_FASTER_WHISPER)
    clips = [{"start": 0.0, "end": 200.0}, {"start": 250.0, "end": 400.0}, {"start": 500.0, "end": 600.0}]
    model = _Model(_Stream([_segment(0.0, 50.0, "a")], CRASH), _Stream([]), _Stream([]))
    resumable_decode.decode(model, "/f.wav", {**CALL, "clip_timestamps": "x"}, clips, consume=_consume())
    words = [call["word_timestamps"] for call in model.calls]
    assert words == [True, False, True]
    off, on = model.calls[1]["clip_timestamps"], model.calls[2]["clip_timestamps"]
    assert 400.0 < 50.0 + BOUND < 500.0, "the bound falls between the second and third clips"
    assert off == [50.0, 200.0, 250.0, 400.0]
    assert on == [500.0, 600.0]


def test_the_span_covers_the_longest_chunk(monkeypatch):
    """The configured chunk length plus the split slack: a crash at a chunk's start still has words off to its end."""
    monkeypatch.setattr(resumable_decode.config, "INTEL_ASR_CHUNK_DURATION", 180, raising=False)
    assert resumable_decode.phrases_span() == 240.0
