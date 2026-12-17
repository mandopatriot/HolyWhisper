"""A translate request on turbo weights gets a 400 through the real route, with turbo detection left intact."""

from unittest import mock

from modules.api.routes import asr as routes_asr
from modules.api.support import translation_guard
from modules.core import whisper_family

#: The integration conftest replaces these for every other test; this one restores the real checks.
real_turbo_model_in_use = whisper_family.turbo_model_in_use
real_unserved_turbo = translation_guard._unserved_turbo


def test_translate_on_turbo_is_a_400_with_the_reason(bazarr_client, monkeypatch, bazarr_wav):
    """POST /asr?task=translate on a turbo deployment with the swap off: 400, the message, and the engine never called."""
    monkeypatch.setattr(whisper_family, "turbo_model_in_use", real_turbo_model_in_use)
    monkeypatch.setattr(translation_guard, "_unserved_turbo", real_unserved_turbo)
    monkeypatch.setenv("TRANSLATE_WITH_LARGE_V3", "false")
    whisper_family.is_turbo.cache_clear()
    with (
        mock.patch.multiple(
            "modules.core.config",
            engines_in_use=mock.MagicMock(return_value=["INTEL-WHISPER"]),
            model_id_for_engine=mock.MagicMock(return_value="/app/model_cache/whisper-openvino-turbo"),
        ),
        mock.patch.object(routes_asr.model_manager, "run_transcription") as decode,
    ):
        with open(bazarr_wav, "rb") as audio:
            response = bazarr_client.post("/asr?task=translate&language=de&output=srt", data={"audio_file": (audio, "a.wav")})
    whisper_family.is_turbo.cache_clear()
    assert response.status_code == 400
    assert "can only transcribe" in response.get_json()["error"]
    assert "/app/model_cache" not in response.get_json()["error"], "no server path in the body"
    decode.assert_not_called()
