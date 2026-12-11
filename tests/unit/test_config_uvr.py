"""Separation tuning settings: defaults unchanged, values parsed and passed through."""

import importlib
import os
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
    """Unset, separation runs exactly as before: batch 1, overlap 0.25, no precision override."""
    module = _load()
    assert module.mdx_params() == {"hop_length": 1024, "segment_size": 256, "overlap": 0.25, "batch_size": 1, "enable_denoise": False}
    assert module.openvino_options() == {}


def test_values_are_parsed_and_passed_through():
    """Batch, overlap, precision and free-form options reach the separator and the provider."""
    module = _load(
        UVR_MDX_BATCH_SIZE="4",
        UVR_MDX_OVERLAP="0.1",
        UVR_OPENVINO_PRECISION="fp16",
        UVR_OPENVINO_OPTIONS="num_streams=2; a=b ;bad",
    )
    assert module.mdx_params()["batch_size"] == 4
    assert module.mdx_params()["overlap"] == pytest.approx(0.1)
    assert module.openvino_options() == {"precision": "FP16", "num_streams": "2", "a": "b"}


@pytest.mark.parametrize(("env", "field", "expected"), [("UVR_MDX_BATCH_SIZE", "batch_size", 1), ("UVR_MDX_OVERLAP", "overlap", 0.25)])
def test_out_of_range_values_fall_back(env, field, expected):
    """A batch of 0 or 99, or an overlap of 0.9, falls back to the default."""
    for raw in ("0", "99", "0.9", "x"):
        assert _load(**{env: raw}).mdx_params()[field] == pytest.approx(expected)


def test_an_unknown_precision_is_ignored():
    """Only FP16, FP32 and ACCURACY are passed to OpenVINO."""
    assert _load(UVR_OPENVINO_PRECISION="int4").openvino_options() == {}


def test_the_provider_gets_the_options_and_the_separator_the_params():
    """The preprocessing provider config carries the precision; the separator gets mdx_params."""
    _load(UVR_OPENVINO_PRECISION="FP16", UVR_MDX_BATCH_SIZE="4")
    with mock.patch.object(provider, "resolve_openvino_device_type_for_preprocessing", return_value="GPU"):
        _, options = provider.openvino_provider_config_for_preprocessing("GPU", "", ["GPU"], 1)
    assert options[0]["precision"] == "FP16" and options[0]["num_streams"] == "1"
    separator = mock.Mock()
    execution.create_separator(lambda: separator, "/tmp/out")
    assert separator.call_args.kwargs["mdx_params"]["batch_size"] == 4
