"""FW_WORD_LEAD_SEC: the steady lead of FASTER-WHISPER's word times, added back by the engine."""

import dataclasses
import importlib
import types
from unittest import mock

import pytest

from modules.core import config_fw_words
from modules.inference.engines import engine_factory, fw_word_lead


@dataclasses.dataclass
class _Word:
    start: float
    end: float
    word: str


@dataclasses.dataclass
class _Segment:
    start: float
    end: float
    text: str
    words: list | None = None


@pytest.mark.parametrize(
    ("raw", "large", "turbo"),
    [(None, 0.15, 0.08), ("", 0.15, 0.08), ("0", 0.0, 0.0), ("0.12", 0.12, 0.12), ("0.6", 0.15, 0.15), ("late", 0.15, 0.15)],
)
def test_each_model_gets_its_own_lead_unless_the_setting_names_one(monkeypatch, raw, large, turbo):
    monkeypatch.delenv("FW_WORD_LEAD_SEC", raising=False)
    if raw is not None:
        monkeypatch.setenv("FW_WORD_LEAD_SEC", raw)
    try:
        importlib.reload(config_fw_words)
        assert (fw_word_lead.lead_for("/cache/whisper"), fw_word_lead.lead_for("/cache/whisper-turbo")) == (large, turbo)
    finally:
        monkeypatch.undo()
        importlib.reload(config_fw_words)


def _transcribe(word_timestamps):
    """What the engine returns for a large-v3 decode of 10 s of audio, with faster-whisper's own times as given."""
    words = [_Word(1.0, 1.4, " Hello"), _Word(1.4, 1.9, " there.")]
    late = [_Word(9.7, 9.95, " Bye.")]
    segments = [_Segment(1.0, 1.9, " Hello there.", words), _Segment(3.0, 4.0, " No words."), _Segment(9.7, 9.95, " Bye.", late)]
    model = mock.Mock()
    model.transcribe.return_value = (iter(segments), types.SimpleNamespace(duration=10.0))
    fake = types.SimpleNamespace(WhisperModel=mock.Mock(return_value=model))
    with mock.patch.dict("sys.modules", {"faster_whisper": fake}):
        engine = engine_factory.FasterWhisperEngine("Systran/faster-whisper-large-v3", device="cpu")
    assert engine.model_id == "Systran/faster-whisper-large-v3"  # word_timing reports this model's lead
    found, _ = engine.transcribe("/tmp/a.wav", language="en", word_timestamps=word_timestamps)
    return [(round(s.start, 2), round(s.end, 2), [(round(w.start, 2), round(w.end, 2)) for w in s.words or []]) for s in found]


def test_words_and_the_segment_times_set_from_them_move_later_but_not_past_the_end():
    assert _transcribe(True) == [(1.15, 2.05, [(1.15, 1.55), (1.55, 2.05)]), (3.0, 4.0, []), (9.85, 9.97, [(9.85, 9.97)])]


def test_words_in_the_last_moments_keep_a_length_and_their_order():
    """Audio cut off right after a word begins: that word and its line ended where they started."""
    spoken = _Segment(9.5, 9.9, " See you", [_Word(9.5, 9.8, " See"), _Word(9.8, 9.9, " you")])
    cut_off = _Segment(9.9, 10.0, " to", [_Word(9.9, 10.0, " to")])
    segments, _ = fw_word_lead.corrected(([spoken, cut_off], types.SimpleNamespace(duration=10.0)), 0.15)
    moved = [(round(s.start, 2), round(s.end, 2), [(round(w.start, 2), round(w.end, 2)) for w in s.words]) for s in segments]
    assert moved == [(9.65, 9.95, [(9.65, 9.9), (9.9, 9.95)]), (9.95, 10.0, [(9.95, 10.0)])]


def test_a_request_without_words_keeps_the_decoders_times():
    assert _transcribe(False)[0][:2] == (1.0, 1.9)
