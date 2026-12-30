"""Separation tuning settings: defaults unchanged, values parsed and passed through."""

import importlib
import os
import re
from pathlib import Path
from unittest import mock

import pytest

from modules.core import config_uvr
from modules.inference.pipeline.preprocessing import execution, provider


@pytest.fixture(autouse=True)
def _reload_after():
    yield
    importlib.reload(config_uvr)


def _load(**env):
    clean = {key: value for key, value in os.environ.items() if not key.startswith("UVR_")}
    clean.update(env)
    with mock.patch.dict(os.environ, clean, clear=True):
        return importlib.reload(config_uvr)


def test_defaults_are_audio_separators_and_the_devices():
    """Unset: batch 1, overlap 0.1 (the validated default), no precision override."""
    module = _load()
    assert module.mdx_params() == {"hop_length": 1024, "segment_size": 256, "overlap": 0.1, "batch_size": 1, "enable_denoise": False}
    assert module.openvino_options() == {}


def test_values_are_parsed_and_passed_through():
    """Batch, overlap, precision and free-form options reach the separator and the provider."""
    module = _load(
        UVR_MDX_BATCH_SIZE="4",
        UVR_MDX_OVERLAP="0.3",
        UVR_OPENVINO_PRECISION="fp16",
        UVR_OPENVINO_OPTIONS="num_streams=2; a=b ;bad;device_type=CPU;cache_dir=/x;precision=FP32",
    )
    assert module.mdx_params()["batch_size"] == 4
    assert module.mdx_params()["overlap"] == pytest.approx(0.3)
    assert module.openvino_options() == {"precision": "FP16", "num_streams": "2", "a": "b"}


@pytest.mark.parametrize(("env", "field", "expected"), [("UVR_MDX_BATCH_SIZE", "batch_size", 1), ("UVR_MDX_OVERLAP", "overlap", 0.1)])
def test_out_of_range_values_fall_back(env, field, expected):
    """A batch of 0 or 99, or an overlap of 0.9, falls back to the default."""
    for raw in ("0", "99", "0.9", "x", "1.5"):
        assert _load(**{env: raw}).mdx_params()[field] == pytest.approx(expected)


def test_an_unknown_precision_is_ignored():
    """Only FP16, FP32 and ACCURACY are passed to OpenVINO."""
    assert _load(UVR_OPENVINO_PRECISION="int4").openvino_options() == {}


def test_the_provider_gets_the_options_and_the_separator_the_params():
    """The preprocessing provider config carries the precision; the separator gets mdx_params."""
    _load(UVR_OPENVINO_PRECISION="FP16", UVR_MDX_BATCH_SIZE="4")
    with mock.patch.object(provider, "resolve_openvino_device_type_for_preprocessing", return_value="GPU"):
        _, options = provider.openvino_provider_config_for_preprocessing("GPU", "", ["GPU"], 1)
    assert options[0]["precision"] == "FP16" and options[0]["num_streams"] == "1" and options[0]["device_type"] == "GPU"
    separator = mock.Mock()
    execution.create_separator(lambda: separator, "/tmp/out")
    assert separator.call_args.kwargs["mdx_params"]["batch_size"] == 4


def test_rejected_values_are_logged(caplog):
    """A precision typo and a reserved or malformed option each leave a warning."""
    with caplog.at_level("WARNING"):
        _load(UVR_OPENVINO_PRECISION="fp8", UVR_OPENVINO_OPTIONS="device_type=CPU;oops")
    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "UVR_OPENVINO_PRECISION" in messages and "device_type=CPU" in messages and "oops" in messages


def test_the_retry_on_another_device_gets_the_same_tuning():
    """try_openvino_candidate_load applies the precision too, keeping the candidate device."""
    _load(UVR_OPENVINO_PRECISION="FP16")
    separator = mock.Mock()
    with (
        mock.patch.object(execution.openvino_resolver, "is_openvino_family_disabled", return_value=False),
        mock.patch.object(execution.openvino_resolver, "set_openvino_context_options") as applied,
    ):
        execution.try_openvino_candidate_load(separator, "GPU.1", "GPU.0", RuntimeError("x"))
    options = applied.call_args.args[0][0]
    assert options["precision"] == "FP16" and options["device_type"].startswith("GPU")


_COMPOSE_DEFAULT = re.compile(r"^\s*- (?P<name>[A-Z_]+)=\$\{(?P=name):-(?P<default>[^}]*)\}\s*$", re.MULTILINE)


_COMPOSE_CASES = [("UVR_MDX_BATCH_SIZE", 1), ("UVR_MDX_OVERLAP", 0.1), ("UVR_OPENVINO_PRECISION", ""), ("UVR_OPENVINO_OPTIONS", "")]


@pytest.mark.parametrize(("name", "default"), _COMPOSE_CASES)
def test_compose_forwards_each_setting_with_the_code_default(name, default):
    """docker-compose.yml forwards every setting, and its default matches the code's."""
    text = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    defaults = {match["name"]: match["default"] for match in _COMPOSE_DEFAULT.finditer(text)}
    assert name in defaults, f"docker-compose.yml does not forward {name}"
    assert type(default)(defaults[name]) == default
    module = _load()
    if name == "UVR_MDX_BATCH_SIZE":
        assert module.UVR_MDX_BATCH_SIZE == default
    if name == "UVR_MDX_OVERLAP":
        assert module.UVR_MDX_OVERLAP == pytest.approx(default)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, False), ("", False), ("false", False), ("0", False), ("true", True), ("ON", True), ("1", True), ("yes", True)],
)
@pytest.mark.parametrize("name", ["UVR_FULL_BAND", "UVR_PREPARE_AHEAD"])
def test_a_switch_is_off_unless_turned_on(monkeypatch, name, raw, expected):
    """Both default to off; only an explicit yes turns one on."""
    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)
    assert getattr(importlib.reload(config_uvr), name) is expected


@pytest.mark.parametrize("name", ["UVR_FULL_BAND", "UVR_PREPARE_AHEAD"])
def test_compose_forwards_a_switch_as_off(name):
    """docker-compose.yml forwards it with the code's default."""
    text = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    defaults = {match["name"]: match["default"] for match in _COMPOSE_DEFAULT.finditer(text)}
    assert defaults.get(name) == "false"
    assert getattr(_load(), name) is False
