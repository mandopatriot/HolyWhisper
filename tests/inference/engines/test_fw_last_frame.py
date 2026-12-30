"""A film whose last window is one frame long gets its subtitle, without the line made up for that frame."""

import gc
import sys
import weakref
from types import SimpleNamespace

import pytest

from modules.inference.engines import faster_whisper_engine


class _Library:
    """faster-whisper's part of this: words need two frames, and it fails with fewer."""

    def __init__(self, *_args, **_kwargs):
        self.model = SimpleNamespace(device="cpu")

    def add_word_timestamps(self, segments, _tokenizer, _encoder_output, num_frames, _before, _after, last_speech_timestamp):
        """Times the words, as the library does it in place."""
        times = [step / 50 for step in range(num_frames // 2)]
        for segment in segments[0]:
            segment["words"] = [{"start": times[0], "end": times[-1]}]
        return last_speech_timestamp


@pytest.fixture(name="load")
def fixture_load(monkeypatch, tmp_path):
    """Load an engine with the library's stand-in. Each test has a class of its own, as the engine changes it."""
    library = SimpleNamespace(WhisperModel=type("WhisperModel", (_Library,), {}))
    monkeypatch.setitem(sys.modules, "faster_whisper", library)
    monkeypatch.setattr(faster_whisper_engine, "_ensure_ct2_weights", str)
    return lambda: faster_whisper_engine.FasterWhisperEngine(str(tmp_path), device="cpu")


@pytest.fixture(name="time_words")
def fixture_time_words(load):
    """Ask the model of a second load for the words of a window of so many frames, and get the window's segments back."""
    load()
    model = load().model

    def time_words(frames):
        window = [{"text": "Thank you."}]
        assert model.add_word_timestamps([window], None, None, frames, "", "", last_speech_timestamp=1.5) == 1.5
        return window

    return time_words


def test_one_frame_has_no_line(time_words):
    """It was an IndexError, and the whole film failed at every try."""
    assert not time_words(1)


@pytest.mark.parametrize("frames", [2, 3, 3000])
def test_any_other_window_keeps_its_words(time_words, frames):
    """Two frames are enough for the library."""
    assert time_words(frames) == [{"text": "Thank you.", "words": [{"start": 0.0, "end": (frames // 2 - 1) / 50}]}]


def test_an_unloaded_model_is_gone_at_once(load):
    """A translation takes turbo out and loads large-v3 right after it, and both don't fit into a small card."""
    engine = load()
    model = weakref.ref(engine.model)
    gc.disable()
    try:
        engine.unload()
        assert model() is None
    finally:
        gc.enable()
