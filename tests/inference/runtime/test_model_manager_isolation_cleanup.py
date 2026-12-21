"""The isolated stem is removed even when language detection after isolation fails."""

from unittest import mock

import pytest

from modules.inference.runtime import model_manager


class _DetectFailed(Exception):
    """An error type language_detection does not catch itself."""


def test_a_failed_language_detection_still_removes_the_isolated_stem():
    model_manager.MODEL_POOL["CPU"] = mock.MagicMock(engine_type="INTEL-WHISPER")
    with (
        mock.patch("modules.core.config.ENABLE_VOCAL_SEPARATION", False),
        mock.patch.object(model_manager, "_isolate_vocals_if_needed", return_value="stem.wav"),
        mock.patch.object(model_manager, "_detect_language_after_isolation", side_effect=_DetectFailed("boom")),
        mock.patch.object(model_manager, "_cleanup_isolated_file_safe") as cleanup,
        pytest.raises(_DetectFailed),
    ):
        model_manager.run_transcription("test.wav", language=None, task="transcribe", batch_size=1)
    cleanup.assert_called_once_with("test.wav", "stem.wav")
