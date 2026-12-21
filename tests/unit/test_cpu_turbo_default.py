"""On a host whose ASR runs on the CPU, the default Whisper weights are large-v3-turbo (config_model_paths)."""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config_model_paths, model_provisioning

FW, INTEL, OPENAI = "FASTER-WHISPER", "INTEL-WHISPER", "OPENAI-WHISPER"
DEFAULT = "Systran/faster-whisper-large-v3"


@pytest.fixture(autouse=True)
def _reset_provisioning_state():
    """Provisioning state is module-global; reset it around every test.

    provision_models() returns early once MODEL_READY is set, so a flag left set by an earlier test
    on the same xdist worker made the provisioning test below see no download at all.
    """
    for event in (model_provisioning.MODEL_READY, model_provisioning.PROVISION_COMPLETE, model_provisioning.PROVISION_STARTED):
        event.clear()
    yield
    for event in (model_provisioning.MODEL_READY, model_provisioning.PROVISION_COMPLETE, model_provisioning.PROVISION_STARTED):
        event.clear()


@pytest.mark.parametrize(
    ("asr_model_set", "engine", "device", "turbo"),
    [
        (False, FW, "CPU", True),
        (False, FW, "cpu", True),
        (True, FW, "CPU", False),  # an explicit ASR_MODEL wins, even when it names large-v3
        (False, FW, "CUDA", False),
        (False, INTEL, "CPU", False),  # OpenVINO on the CPU (an NPU fallback) keeps its own weights
        (False, INTEL, "GPU", False),
        (False, OPENAI, "CPU", False),
    ],
)
def test_turbo_only_for_faster_whisper_on_the_cpu_without_an_explicit_model(asr_model_set, engine, device, turbo):
    """CUDA, INTEL-WHISPER, OPENAI-WHISPER and an explicit ASR_MODEL keep their weights."""
    assert config_model_paths.cpu_turbo(asr_model_set=asr_model_set, asr_engine=engine, device=device) is turbo


def _paths(turbo, engine=FW, asr_env=DEFAULT):
    return config_model_paths.resolve_model_paths(
        asr_engine=engine,
        asr_env=asr_env,
        model_id=asr_env,
        default_model=DEFAULT,
        ov_cache_dir="/app/model_cache",
        ov_model_path="/nonexistent",
        turbo=turbo,
    )


def test_turbo_weights_get_their_own_cache_directory_and_repo():
    """Never mixed with large-v3's: whisper-turbo, downloaded from large-v3-turbo."""
    paths = _paths(turbo=True)
    assert paths["MODEL_ID"] == paths["CT2_CACHE_DIR"] == "/app/model_cache/whisper-turbo"
    assert paths["CT2_REPO_ID"] == "large-v3-turbo"
    assert paths["MODEL_ID_BY_ENGINE"][FW] == "/app/model_cache/whisper-turbo"


def test_without_turbo_the_default_stays_large_v3():
    """Everywhere else: the whisper cache directory, from Systran/faster-whisper-large-v3."""
    paths = _paths(turbo=False)
    assert paths["MODEL_ID"] == paths["CT2_CACHE_DIR"] == "/app/model_cache/whisper"
    assert paths["CT2_REPO_ID"] == DEFAULT


def test_provisioning_downloads_the_repo_for_the_default_directory():
    """The default cache directory is filled from CT2_REPO_ID: large-v3-turbo on a CPU host."""
    paths = _paths(turbo=True)
    config = SimpleNamespace(
        ASR_ENGINE=FW,
        MODEL_ID=paths["MODEL_ID"],
        CT2_CACHE_DIR=paths["CT2_CACHE_DIR"],
        CT2_REPO_ID=paths["CT2_REPO_ID"],
        OV_MODEL_PATH="/app/model_cache/whisper-openvino",
        UVR_MODEL_DIR="/app/model_cache/preprocessing_models",
        PERSISTENT_TEMP_DIR="/tmp/whisper",
        ENABLE_VOCAL_SEPARATION=False,
    )
    with (
        mock.patch.object(model_provisioning, "ensure_ct2_whisper", return_value=True) as ensure,
        mock.patch.object(model_provisioning.config_sung, "SUNG_LINES", "never"),
    ):
        assert model_provisioning.provision_models(config) is True
    ensure.assert_called_once_with("/app/model_cache/whisper-turbo", "large-v3-turbo")


@pytest.mark.parametrize(
    ("environ", "is_set"), [({}, False), ({"ASR_MODEL": ""}, False), ({"ASR_MODEL": "  "}, False), ({"ASR_MODEL": DEFAULT}, True)]
)
def test_an_empty_asr_model_from_compose_counts_as_unset(environ, is_set):
    """Compose forwards ${ASR_MODEL:-}: empty must still let a CPU host get turbo; any value is a choice."""
    assert config_model_paths.model_is_set(environ) is is_set


@pytest.mark.parametrize(("ov_turbo", "subdir"), [(True, "whisper-openvino-turbo"), (False, "whisper-openvino")])
def test_intel_gets_turbo_unless_large_v3_was_asked_for(ov_turbo, subdir):
    """ASR_MODEL unset: the turbo export's directory. Set (to the large-v3 id): large-v3's own."""
    paths = config_model_paths.resolve_model_paths(
        asr_engine="INTEL-WHISPER",
        asr_env=DEFAULT,
        model_id="OpenVINO",
        default_model=DEFAULT,
        ov_cache_dir="/app/model_cache",
        ov_model_path="/nonexistent",
        ov_turbo=ov_turbo,
    )
    assert paths["MODEL_ID"] == f"/app/model_cache/{subdir}"
    assert paths["OV_MODEL_PATH"] == f"/app/model_cache/{subdir}"


def test_a_baked_turbo_directory_is_not_used_for_an_explicit_large_v3(tmp_path):
    """A baked directory serves only the default; an explicit large-v3 keeps its own cache."""
    baked = tmp_path / "whisper-openvino-turbo"
    baked.mkdir()
    paths = config_model_paths.resolve_model_paths(
        asr_engine="INTEL-WHISPER",
        asr_env=DEFAULT,
        model_id="OpenVINO",
        default_model=DEFAULT,
        ov_cache_dir="/app/model_cache",
        ov_model_path=str(baked),
        ov_turbo=False,
    )
    assert paths["OV_MODEL_PATH"] == "/app/model_cache/whisper-openvino"
