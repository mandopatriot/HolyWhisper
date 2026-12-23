"""When speech starts again, noted from the detector's own run (modules/inference/pipeline/speech_starts.py)."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import utils
from modules.inference.pipeline import speech_starts
from tests.inference.engines import worker_fixtures


@pytest.fixture(autouse=True)
def _own_request(monkeypatch):
    """Each test is its own request, and no warning was given yet."""
    utils.THREAD_CONTEXT.reset()
    monkeypatch.setattr(speech_starts, "_WARNED", [])
    yield
    utils.THREAD_CONTEXT.reset()


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.1, 0.1, 0.6], [0.064]),
        ([0.1, 0.6, 0.6], []),
        ([0.6, 0.1, 0.4, 0.6], []),
        ([0.6, 0.1, 0.1, 0.4, 0.6, 0.9], [0.128]),
        ([0.1, 0.1, 0.6, 0.1, 0.1, 0.6], [0.064, 0.16]),
        ([0.9, 0.9, 0.9], []),
        ([], []),
    ],
    ids=["after 64 ms", "after 32 ms", "a dip", "rising slowly", "twice", "never silent", "nothing"],
)
def test_speech_starts_after_two_silent_steps(values, expected):
    """A start is the first clear step of speech after at least 64 ms of silence."""
    assert speech_starts.starts_in(values) == expected


def test_the_detectors_run_is_listened_to_once(monkeypatch):
    """The scan gives its regions as before, and its values once, however often a decode began."""
    detector = worker_fixtures.fake_detector()
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", detector)
    audio = np.zeros(100 * 512, dtype=np.float32)
    before = detector.get_speech_timestamps(audio)
    speech_starts.begin()
    listener = detector.get_vad_model
    speech_starts.begin()
    assert detector.get_vad_model is listener
    assert detector.get_speech_timestamps(audio) == before
    assert detector.runs == 2
    assert speech_starts.heard() == (3.2, [0.992, 2.24], [[31, 62], [70, 100]])


def test_a_new_decode_forgets_the_last_one():
    """The worker serves many requests, and a shorter film after a longer one must get its own times."""
    speech_starts.begin("FASTER-WHISPER")
    speech_starts.note((60.0, [1.0], []))
    speech_starts.begin("INTEL-WHISPER")
    assert speech_starts.heard() is None
    assert speech_starts.engine() == "INTEL-WHISPER"
    speech_starts.begin()
    assert speech_starts.engine() == ""
    assert speech_starts.times() == []


def test_the_whole_films_times_stay_when_a_slice_is_scanned():
    """A resumed decode and a filled gap scan a slice, whose times count from its own start."""
    speech_starts.note((60.0, [1.0, 7.5], []))
    speech_starts.note((12.0, [3.0], []))
    speech_starts.note(None)
    assert speech_starts.times() == [1.0, 7.5]
    speech_starts.note([60.0, [1.0], []])
    assert speech_starts.times() == [1.0]


def test_a_detector_that_changed_is_named_once(monkeypatch, caplog):
    """Without the function there are no times, one warning, and the scan is left alone."""
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", SimpleNamespace())
    speech_starts.begin()
    speech_starts.begin()
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert speech_starts.times() == []


def test_without_faster_whisper_nothing_is_said(monkeypatch, caplog):
    """An image without the package has no detector at all, which vad.py reports itself."""
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", None)
    speech_starts.begin()
    assert not caplog.records
    assert speech_starts.heard() is None
