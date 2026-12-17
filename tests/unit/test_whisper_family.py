"""Tests for modules/core/whisper_family.py: telling large-v3-turbo from large-v3."""

import importlib
import json

import pytest

from modules.core import whisper_family


@pytest.fixture(autouse=True)
def _fresh():
    whisper_family.is_turbo.cache_clear()
    yield
    whisper_family.is_turbo.cache_clear()


def _model(tmp_path, name, config):
    """A model directory named ``name`` holding ``config`` as its config.json (None: no file)."""
    path = tmp_path / name
    path.mkdir()
    if config is not None:
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    ("encoder", "decoder", "turbo"),
    [(32, 4, True), (32, 32, False), (4, 4, False), (32, 2, False)],
    ids=["turbo", "large-v3", "tiny", "distil"],
)
def test_the_encoder_and_decoder_depth_decide(tmp_path, encoder, decoder, turbo):
    """Turbo is large-v3's 32-layer encoder on a 4-layer decoder; tiny (4/4) and distil (32/2) are not."""
    config = {"encoder_layers": encoder, "decoder_layers": decoder}
    assert whisper_family.is_turbo(_model(tmp_path, "whisper-openvino-turbo", config)) is turbo


@pytest.mark.parametrize(
    ("name", "turbo"), [("whisper-turbo", True), ("whisper-openvino-turbo", True), ("whisper-openvino", False), ("whisper", False)]
)
def test_a_config_without_the_depth_falls_back_to_the_name(tmp_path, name, turbo):
    """A CTranslate2 conversion often omits the layer counts; its directory name answers."""
    assert whisper_family.is_turbo(_model(tmp_path, name, {"num_mel_bins": 128})) is turbo


@pytest.mark.parametrize(
    ("model", "turbo"),
    [("large-v3-turbo", True), ("OpenVINO/whisper-large-v3-turbo-fp16-ov", True), ("Systran/faster-whisper-large-v3", False), ("", False)],
)
def test_before_provisioning_the_id_answers(model, turbo):
    """No files yet: the hub id or directory name decides."""
    assert whisper_family.is_turbo(model) is turbo


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        ({"INTEL-WHISPER": "/m/whisper-openvino-turbo"}, "/m/whisper-openvino-turbo"),
        ({"INTEL-WHISPER": "/m/whisper-openvino"}, None),
        ({"INTEL-WHISPER": "/m/whisper-openvino", "FASTER-WHISPER": "/m/whisper-turbo"}, "/m/whisper-turbo"),
        ({}, None),
    ],
)
def test_turbo_model_in_use_names_the_first_turbo_weights(monkeypatch, models, expected):
    """Every engine this deployment loads is checked; the first one on turbo weights is named, else None."""
    config = importlib.import_module("modules.core.config")
    monkeypatch.setattr(config, "engines_in_use", lambda: list(models))
    monkeypatch.setattr(config, "model_id_for_engine", lambda engine: models[engine])
    assert whisper_family.turbo_model_in_use() == expected
