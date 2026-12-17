"""Tests for modules/api/support/translation_guard.py: no translate request is answered by turbo."""

from unittest import mock

import pytest

from modules.api.routes import asr as routes_asr
from modules.api.support import request_utils, translation_guard
from modules.api.support.translation_guard import checked_for_translation
from modules.core import whisper_family

TURBO = "/app/model_cache/whisper-openvino-turbo"
LARGE = "/app/model_cache/whisper-openvino"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """No swap to large-v3 unless a test turns it on: these tests are about the refusal."""
    monkeypatch.setenv("TRANSLATE_WITH_LARGE_V3", "false")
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


@pytest.mark.parametrize("task", ["translate", "Translate", " TRANSLATE "])
def test_translate_on_turbo_is_refused_with_a_400_message(task):
    """The message names the model and says what to do instead, however the task is spelled."""
    with _deployment({"INTEL-WHISPER": TURBO}), pytest.raises(ValueError, match="large-v3-turbo.*can only transcribe"):
        checked_for_translation({"task": task, "language": "de"})


def test_transcribe_on_turbo_passes():
    """Only translation is refused."""
    params = {"task": "transcribe", "language": "de"}
    with _deployment({"INTEL-WHISPER": TURBO}):
        assert checked_for_translation(params) is params


def test_translate_on_large_v3_passes():
    """large-v3 translates; nothing changes for it."""
    with _deployment({"INTEL-WHISPER": LARGE}):
        assert translation_guard.refusal({"task": "translate"}) is None


@pytest.mark.parametrize(
    "models",
    [
        {"FASTER-WHISPER": "/app/model_cache/whisper", "INTEL-WHISPER": TURBO},
        {"FASTER-WHISPER": "/app/model_cache/whisper-turbo", "INTEL-WHISPER": LARGE},
        {"FASTER-WHISPER": "/app/model_cache/whisper-turbo"},
    ],
    ids=["turbo-on-intel", "turbo-on-faster-whisper", "cpu-default"],
)
def test_turbo_on_either_engine_refuses(models):
    """A translate request could land on either unit, so turbo on one refuses it; so does the CPU default."""
    with _deployment(models):
        assert translation_guard.refusal({"task": "translate"})


@pytest.mark.parametrize("engine", ["PARAKEET", "CANARY"])
@pytest.mark.parametrize(("companion", "refused"), [("large-v3-turbo", True), ("Systran/faster-whisper-large-v3", False)])
def test_a_nemo_engine_is_judged_by_its_whisper_companion(engine, companion, refused):
    """The companion loads ASR_MODEL and answers the languages the NeMo model doesn't: turbo there refuses too."""
    with _deployment({engine: companion}):
        assert bool(translation_guard.refusal({"task": "translate"})) is refused


def test_the_message_names_no_path():
    """A custom ASR_MODEL path never reaches the 400 body."""
    with _deployment({"INTEL-WHISPER": "/srv/secret/whisper-openvino-turbo"}):
        assert "/srv/secret" not in translation_guard.refusal({"task": "translate"})


@pytest.mark.parametrize(
    ("path", "query"),
    [("/asr", {"task": "translate", "language": "de"}), ("/v1/audio/translations", {"language": "de"})],
    ids=["asr-task-translate", "translations-endpoint"],
)
def test_the_route_params_builder_refuses(path, query):
    """The parameter builder runs the guard on /asr with task=translate and on the translations endpoint without a task."""
    request = mock.MagicMock()
    request.url.path = path
    request.query_params = query
    with _deployment({"INTEL-WHISPER": TURBO}), pytest.raises(ValueError, match="can only transcribe") as raised:
        routes_asr.get_request_params(request, {})
    message, status = request_utils.handle_error(raised.value)
    assert status == 400 and "can only transcribe" in message


@pytest.mark.parametrize("engine", ["INTEL-WHISPER", "FASTER-WHISPER"])
def test_with_the_swap_on_turbo_translates_instead_of_refusing(monkeypatch, engine):
    """TRANSLATE_WITH_LARGE_V3 (on by default): the unit swaps to large-v3, so the request is served."""
    monkeypatch.setenv("TRANSLATE_WITH_LARGE_V3", "true")
    monkeypatch.setattr("modules.core.config.OV_CACHE_DIR", "/app/model_cache", raising=False)
    with _deployment({engine: TURBO}):
        assert translation_guard.refusal({"task": "translate"}) is None


@pytest.mark.parametrize("engine", ["PARAKEET", "CANARY"])
def test_with_the_swap_on_a_turbo_companion_still_refuses(monkeypatch, engine):
    """The NeMo engines have no swap, so a turbo companion is still refused."""
    monkeypatch.setenv("TRANSLATE_WITH_LARGE_V3", "true")
    monkeypatch.setattr("modules.core.config.OV_CACHE_DIR", "/app/model_cache", raising=False)
    with _deployment({engine: "large-v3-turbo"}):
        assert translation_guard.refusal({"task": "translate"})
