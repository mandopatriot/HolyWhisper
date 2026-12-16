"""Tests for modules/api/support/translation_guard.py: no translate request is answered by turbo."""

from unittest import mock

import pytest

from modules.api.support import request_utils, translation_guard
from modules.core import whisper_family

TURBO = "/app/model_cache/whisper-openvino-turbo"
LARGE = "/app/model_cache/whisper-openvino"


@pytest.fixture(autouse=True)
def _fresh():
    whisper_family.is_turbo.cache_clear()
    yield
    whisper_family.is_turbo.cache_clear()


def _deployment(models):
    """Patch config so ``models`` maps each engine in use to its weights."""
    return mock.patch.multiple(
        "modules.core.config",
        engines_in_use=mock.MagicMock(return_value=list(models)),
        model_id_for_engine=mock.MagicMock(side_effect=models.get),
    )


def test_translate_on_turbo_is_refused_with_a_400_message():
    """The message names the model and says what to do instead."""
    with _deployment({"INTEL-WHISPER": TURBO}), pytest.raises(ValueError, match="large-v3-turbo .*can only transcribe"):
        translation_guard.checked({"task": "translate", "language": "de"})


def test_transcribe_on_turbo_passes():
    """Only translation is refused."""
    params = {"task": "transcribe", "language": "de"}
    with _deployment({"INTEL-WHISPER": TURBO}):
        assert translation_guard.checked(params) is params


def test_translate_on_large_v3_passes():
    """large-v3 translates; nothing changes for it."""
    with _deployment({"INTEL-WHISPER": LARGE}):
        assert translation_guard.refusal({"task": "translate"}) is None


def test_a_hybrid_host_with_turbo_on_either_unit_refuses():
    """A translate request could land on either unit, so turbo on one refuses it."""
    with _deployment({"FASTER-WHISPER": "/app/model_cache/whisper", "INTEL-WHISPER": TURBO}):
        assert translation_guard.refusal({"task": "translate"})


def test_a_nemo_engine_is_not_judged_by_its_weights():
    """PARAKEET and CANARY route translation to their large-v3 companion."""
    with _deployment({"PARAKEET": "large-v3-turbo"}):
        assert translation_guard.refusal({"task": "translate"}) is None


def test_the_route_turns_it_into_a_400():
    """The /asr route's error handler gives a ValueError its own message and a 400."""
    with _deployment({"INTEL-WHISPER": TURBO}), pytest.raises(ValueError) as raised:
        translation_guard.checked({"task": "translate"})
    message, status = request_utils.handle_error(raised.value)
    assert status == 400 and "can only transcribe" in message
