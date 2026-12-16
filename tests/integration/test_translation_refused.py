"""A translate request on turbo weights gets a 400 through the real route, with turbo detection left intact."""

from unittest import mock

from modules.api.support import translation_guard
from modules.core import whisper_family

#: The integration conftest replaces this for every other test; this one restores the real lookup.
real_whisper_models = translation_guard.whisper_models


def test_translate_on_turbo_is_a_400_with_the_reason(bazarr_client, monkeypatch, bazarr_wav):
    """POST /asr?task=translate on a turbo deployment: 400, the message, and no decode."""
    monkeypatch.setattr(translation_guard, "whisper_models", real_whisper_models)
    whisper_family.is_turbo.cache_clear()
    with mock.patch.multiple(
        "modules.core.config",
        engines_in_use=mock.MagicMock(return_value=["INTEL-WHISPER"]),
        model_id_for_engine=mock.MagicMock(return_value="/app/model_cache/whisper-openvino-turbo"),
    ):
        with open(bazarr_wav, "rb") as audio:
            response = bazarr_client.post("/asr?task=translate&language=de&output=srt", data={"audio_file": (audio, "a.wav")})
    whisper_family.is_turbo.cache_clear()
    assert response.status_code == 400
    assert "can only transcribe" in response.get_json()["error"]
