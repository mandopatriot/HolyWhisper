"""word_timing.markers: the top-level word_timing field, and the INTEL lead marker beside it."""

import pytest

from modules.core import config_intel
from modules.inference.runtime import word_timing

WORDS = [{"start": 0.0, "end": 1.0, "text": "hi", "words": [{"word": " hi", "start": 0.1, "end": 0.4, "probability": 0.9}]}]


@pytest.fixture(autouse=True)
def _lead(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)


@pytest.mark.parametrize(
    ("engine", "kind"),
    [("FASTER-WHISPER", "dtw"), ("OPENAI-WHISPER", "dtw"), ("PARAKEET", "asr"), ("CANARY", "asr")],
)
def test_each_engine_names_its_method(engine, kind):
    """Only INTEL-WHISPER corrects its DTW lead, so only it carries word_lead_corrected_sec."""
    assert word_timing.markers(engine, WORDS) == {"word_timing": kind}


def test_intel_words_are_dtw_with_the_lead_it_added():
    assert word_timing.markers("INTEL-WHISPER", WORDS) == {"word_timing": "dtw", "word_lead_corrected_sec": 0.17}


def test_words_diarization_aligned_are_align_and_were_never_corrected():
    """WhisperX alignment replaced the INTEL words: no lead marker, whatever the engine."""
    aligned = [{**WORDS[0], "speaker": "SPEAKER_00"}, {"start": 1.0, "end": 2.0, "text": "x", "speaker": None}]
    assert word_timing.markers("INTEL-WHISPER", aligned) == {"word_timing": "align"}
    assert word_timing.markers("FASTER-WHISPER", aligned) == {"word_timing": "align"}


@pytest.mark.parametrize(
    "segments", [[], [{"start": 0.0, "end": 1.0, "text": "hi"}], [{"start": 0.0, "end": 1.0, "text": "hi", "words": []}]]
)
def test_an_answer_without_words_gets_neither_field(segments):
    assert not word_timing.markers("INTEL-WHISPER", segments)
    assert not word_timing.markers("PARAKEET", [{**seg, "speaker": "SPEAKER_00"} for seg in segments])


def test_an_engine_with_no_known_method_gets_no_field():
    """WhisperX's own transcribe returns no words; any other engine is not guessed at."""
    assert not word_timing.markers("WHISPERX", WORDS)
    assert not word_timing.markers("", WORDS)
