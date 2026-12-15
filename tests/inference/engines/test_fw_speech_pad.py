"""VAD_SPEECH_PAD_MS reaches faster-whisper only when it is set; unset keeps faster-whisper's 400 ms."""

from unittest import mock

import pytest

from modules.core import config, config_fw_vad
from modules.inference.engines import engine_factory, faster_whisper_engine


@pytest.mark.parametrize(
    ("raw", "expected"), [(None, None), ("", None), ("800", 800), (" 1200 ", 1200), ("0", 0), ("-1", None), ("lots", None)]
)
def test_only_a_whole_number_of_zero_or_more_counts(monkeypatch, raw, expected):
    """Unset, empty, negative or not a number: None, so faster-whisper keeps its own default."""
    if raw is None:
        monkeypatch.delenv("VAD_SPEECH_PAD_MS", raising=False)
    else:
        monkeypatch.setenv("VAD_SPEECH_PAD_MS", raw)
    assert config_fw_vad.speech_pad_ms() == expected


def test_unset_leaves_speech_pad_out(monkeypatch):
    """Without a value, faster-whisper gets only threshold and minimum silence, as before."""
    monkeypatch.setattr(config_fw_vad, "FW_SPEECH_PAD_MS", None)
    assert faster_whisper_engine.vad_parameters() == {
        "min_silence_duration_ms": config.VAD_MIN_SILENCE_DURATION_MS,
        "threshold": config.VAD_THRESHOLD,
    }


def test_a_set_value_reaches_the_model(monkeypatch):
    """VAD_SPEECH_PAD_MS=800 becomes speech_pad_ms=800 in the call to faster-whisper."""
    monkeypatch.setattr(config_fw_vad, "FW_SPEECH_PAD_MS", 800)
    library = mock.MagicMock()
    model = library.WhisperModel.return_value
    model.transcribe.return_value = (iter([]), mock.MagicMock())
    with mock.patch("importlib.import_module", return_value=library):
        engine = engine_factory.FasterWhisperEngine(
            model_id="test-model", device="cpu", device_index=0, compute_type="int8", cpu_threads=4, download_root="/tmp"
        )
        engine.transcribe("dummy.wav", language="en")
    assert model.transcribe.call_args.kwargs["vad_parameters"]["speech_pad_ms"] == 800
