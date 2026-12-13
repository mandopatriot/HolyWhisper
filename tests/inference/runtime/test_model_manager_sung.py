"""model_manager hands the decoded segments to sung_lines, with the request's audio and what was decoded."""

from unittest import mock

from modules.inference.runtime import model_manager


def test_run_transcription_hands_sung_lines_the_mix_and_what_was_decoded():
    """The request's audio, the isolated stem and the preemption check; what comes back is what the answer carries."""
    mock_model = mock.MagicMock(engine_type="INTEL-WHISPER")
    mock_info = mock.MagicMock(language="en", language_probability=0.9, duration=10.0)
    mock_model.transcribe.return_value = ([mock.MagicMock(start=0.0, end=1.0, text=" La la")], mock_info)
    model_manager.MODEL_POOL["CPU"] = mock_model
    sung = [{"start": 0.0, "end": 1.0, "text": "La la", "sung": True, "scene": True}]
    with (
        mock.patch("modules.core.config.ENABLE_VOCAL_SEPARATION", False),
        mock.patch("modules.core.config_sung.SUNG_LINES_MARKS", True),
        mock.patch.object(model_manager, "_isolate_vocals_if_needed", return_value="stem.wav"),
        mock.patch.object(model_manager, "_cleanup_isolated_file_safe"),
        mock.patch.object(model_manager.speech_check, "drop_unspoken_stock_phrases", side_effect=lambda segments, _path: segments),
        mock.patch.object(model_manager.sung_lines, "apply", return_value=sung) as apply,
    ):
        result = model_manager.run_transcription("test.wav", language="en", task="transcribe", batch_size=1)
    assert [(seg["start"], seg["end"], seg["text"]) for seg in apply.call_args.args[0]] == [(0.0, 1.0, "La la")]
    assert apply.call_args.args[1:] == ("test.wav", "stem.wav", model_manager.check_preemption)
    assert result["segments"] == sung
    assert "♪ La la ♪" in result["text"]
