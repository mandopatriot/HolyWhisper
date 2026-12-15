"""VAD_SPEECH_PAD_MS reaches faster-whisper only when it is set; unset keeps faster-whisper's 400 ms."""

from unittest import mock

import pytest

from modules.core import config, config_fw_vad
from modules.inference.engines import engine_factory, faster_whisper_engine
from modules.inference.runtime import decode_options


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


def test_the_requests_decode_options_and_each_gap_carry_the_pad(monkeypatch):
    """The request path replaces the engine's vad_parameters, so it must carry the pad too (a CPU run showed it didn't)."""
    monkeypatch.setattr(config_fw_vad, "FW_SPEECH_PAD_MS", 1200)
    assert config_fw_vad.with_speech_pad({"threshold": 0.3})["speech_pad_ms"] == 1200
    options = decode_options.for_decode({"language": "en", "task": "transcribe", "vad_filter": True}, False)
    assert options["vad_parameters"]["speech_pad_ms"] == 1200
    monkeypatch.setattr(config_fw_vad, "FW_SPEECH_PAD_MS", None)
    options = decode_options.for_decode({"language": "en", "task": "transcribe", "vad_filter": True}, False)
    assert "speech_pad_ms" not in options["vad_parameters"]


def test_a_bad_value_warns_and_is_ignored(monkeypatch, caplog):
    """VAD_SPEECH_PAD_MS=lots used to stop startup (int() in config); now it warns and is treated as unset."""
    monkeypatch.setenv("VAD_SPEECH_PAD_MS", "lots")
    with caplog.at_level("WARNING"):
        assert config_fw_vad.speech_pad_ms() is None
    assert "VAD_SPEECH_PAD_MS=lots is not a whole number of 0 or more; ignoring it." in caplog.text
    monkeypatch.setattr(config_fw_vad, "FW_SPEECH_PAD_MS", None)
    assert config_fw_vad.with_speech_pad({"threshold": 0.3}) == {"threshold": 0.3}
