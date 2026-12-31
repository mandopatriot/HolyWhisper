"""A window whose words can't be timed keeps its text, and the film its subtitle."""

import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from modules.inference.engines import faster_whisper_engine, fw_no_word_times


class _Request:
    """Stands for the tokenizer that faster-whisper makes for each request."""


@pytest.fixture(name="library")
def fixture_library():
    """The library's model class, twice prepared as two loads do it. It times "good" and fails with any other text."""

    class Library:
        """The one method this is about."""

        def find_alignment(self, _tokenizer, text_tokens, _encoder_output, _num_frames, median_filter_width=7):
            """As the library fails with an alignment that has nothing in it."""
            times = [0.5][: len(text_tokens) if text_tokens == ["good"] else 0]
            return [[{"word": "good", "start": times[0], "width": median_filter_width}]]

    fw_no_word_times.bear(Library)
    once = Library.find_alignment
    fw_no_word_times.bear(Library)
    assert Library.find_alignment is once
    return Library()


def test_words_that_can_be_timed_are_the_librarys(library, caplog):
    """Its answer comes back as it is, with every argument handed on."""
    assert library.find_alignment(_Request(), ["good"], None, 3000, median_filter_width=5) == [[{"word": "good", "start": 0.5, "width": 5}]]
    assert not caplog.records


def test_a_window_without_word_times_goes_on(library, caplog):
    """Each text of the window gets an empty list of words. The log says it once for each decode, not for each window."""
    first, second = _Request(), _Request()
    with caplog.at_level(logging.WARNING):
        answers = [library.find_alignment(request, ["a", "b"], None, 3000) for request in (first, first, second)]
    assert answers == [[[], []]] * 3
    assert len(caplog.records) == 2


def test_any_other_error_is_still_one():
    """A card that fails must not look like a film without word times."""

    class Library:
        """Fails otherwise."""

        def find_alignment(self, *_args):
            """As the card does it."""
            raise RuntimeError("CUDA failed with error out of memory")

    fw_no_word_times.bear(Library)
    with pytest.raises(RuntimeError):
        Library().find_alignment(_Request(), ["a"], None, 3000)


def test_the_engine_puts_it_on(monkeypatch, tmp_path):
    """A loaded engine's model goes on without word times."""

    class Library:
        """Never has any."""

        def __init__(self, *_args, **_kwargs):
            self.model = SimpleNamespace(device="cpu")

        def find_alignment(self, *_args):
            """As the library fails."""
            return [][0]

        def add_word_timestamps(self, *_args, **_kwargs):
            """Not asked here, but the engine puts something on it as well."""

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Library))
    monkeypatch.setattr(faster_whisper_engine, "_ensure_ct2_weights", str)
    engine = faster_whisper_engine.FasterWhisperEngine(str(tmp_path), device="cpu")
    assert engine.model.find_alignment(_Request(), ["a"], None, 3000) == [[]]


def test_a_library_without_that_method_is_left_alone():
    """It loads and works as it is."""
    library = SimpleNamespace()
    fw_no_word_times.bear(library)
    assert not vars(library)


def test_the_real_library_keeps_the_texts_and_their_times(monkeypatch):
    """Only where it's installed: the model answers with an alignment that has nothing in it."""
    real = pytest.importorskip("faster_whisper.transcribe").WhisperModel
    plain = getattr(real.find_alignment, "__wrapped__", real.find_alignment)
    monkeypatch.setattr(real, "find_alignment", plain)
    tokenizer = _Request()
    tokenizer.eot, tokenizer.sot_sequence = 50, [51]
    tokenizer.split_to_word_tokens = lambda tokens: (["Hi", "."] + ["end"], [[token] for token in tokens])
    aligned = SimpleNamespace(align=lambda *_args, **_kwargs: [SimpleNamespace(text_token_probs=np.array([]), alignments=[])])
    model = SimpleNamespace(model=aligned, frames_per_second=100, tokens_per_second=50)
    model.find_alignment = lambda *args: real.find_alignment(model, *args)
    window = [{"seek": 1000, "start": 10.0, "end": 12.0, "tokens": [1, 2], "text": "Hi."}]

    def time_words():
        return real.add_word_timestamps(model, [window], tokenizer, None, 3000, "", "", last_speech_timestamp=4.0)

    with pytest.raises(IndexError):
        time_words()
    fw_no_word_times.bear(real)
    assert time_words() == 4.0
    assert window == [{"seek": 1000, "start": 10.0, "end": 12.0, "tokens": [1, 2], "text": "Hi.", "words": []}]
