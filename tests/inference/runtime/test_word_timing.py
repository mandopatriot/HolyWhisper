"""word_timing.markers: the top-level word_timing field, and the INTEL lead marker beside it."""

import pytest

from modules.core import config_intel
from modules.inference.runtime import word_timing

WORDS = [{"start": 0.0, "end": 1.0, "text": "hi", "words": [{"word": " hi", "start": 0.1, "end": 0.4, "probability": 0.9}]}]


@pytest.fixture(autouse=True)
def _lead(monkeypatch):
    monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)


def _seg(start, kind=None):
    seg = {"start": start, "end": start + 1.0, "text": "w", "words": [{"word": " w", "start": start, "end": start + 0.5}]}
    return {**seg, "word_timing": kind} if kind else seg


@pytest.mark.parametrize("engine", ["FASTER-WHISPER", "OPENAI-WHISPER", "PARAKEET", "CANARY"])
def test_untagged_words_are_dtw(engine):
    """Only INTEL-WHISPER corrects its DTW lead, so only it carries word_lead_corrected_sec.

    PARAKEET and CANARY words without a tag came from their Whisper companion.
    """
    assert word_timing.markers(engine, [_seg(0.0)]) == {"word_timing": "dtw"}


@pytest.mark.parametrize("engine", ["PARAKEET", "CANARY"])
def test_a_nemo_models_own_words_are_asr_and_the_tag_is_removed(engine):
    segments = [_seg(0.0, "asr"), _seg(1.0, "asr"), {"start": 2.0, "end": 3.0, "text": "no words"}]
    assert word_timing.markers(engine, segments) == {"word_timing": "asr"}
    assert all("word_timing" not in seg for seg in segments)


def test_runs_split_between_the_model_and_its_companion_are_mixed_and_each_segment_says_which():
    segments = [_seg(0.0, "asr"), _seg(1.0), {"start": 2.0, "end": 3.0, "text": "no words"}]
    assert word_timing.markers("PARAKEET", segments) == {"word_timing": "mixed"}
    assert [seg.get("word_timing") for seg in segments] == ["asr", "dtw", None]


@pytest.mark.parametrize(("model", "lead"), [("/models/whisper-openvino", 0.17), ("/models/whisper-openvino-turbo", 0.08)])
def test_intel_words_are_dtw_with_the_lead_its_model_got(monkeypatch, model, lead):
    """The marker reports the lead for the model the INTEL unit runs: turbo's is smaller."""
    monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SET", False)
    monkeypatch.setattr(word_timing.config, "model_id_for_engine", lambda engine: model)
    assert word_timing.markers("INTEL-WHISPER", WORDS) == {"word_timing": "dtw", "word_lead_corrected_sec": lead}


def test_words_diarization_aligned_are_align_and_were_never_corrected():
    """WhisperX alignment replaced the INTEL words: no lead marker, whatever the engine."""
    aligned = [{**WORDS[0], "speaker": "SPEAKER_00"}, {"start": 1.0, "end": 2.0, "text": "x", "speaker": None}]
    assert word_timing.markers("INTEL-WHISPER", aligned) == {"word_timing": "align"}
    assert word_timing.markers("FASTER-WHISPER", aligned) == {"word_timing": "align"}
    tagged = [{**_seg(0.0, "asr"), "speaker": "SPEAKER_00"}]
    assert word_timing.markers("PARAKEET", tagged) == {"word_timing": "align"} and "word_timing" not in tagged[0]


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
    tagged = [_seg(0.0, "asr"), _seg(1.0)]
    assert not word_timing.markers("WHISPERX", tagged) and all("word_timing" not in seg for seg in tagged)
