"""A setting that is there but empty takes its default, as ``FFMPEG_HWACCEL=`` in an env file does."""

import pytest

from tests.config_reload_helpers import reloaded_config, restore_config_after_reload

_ = restore_config_after_reload
pytestmark = pytest.mark.usefixtures("restore_config_after_reload")


@pytest.mark.parametrize("empty", ["", "  "])
@pytest.mark.parametrize(
    ("name", "attribute", "default"),
    [
        ("FFMPEG_HWACCEL", "FFMPEG_HWACCEL", "none"),
        ("VOCAL_SEPARATION_MODEL", "VOCAL_SEPARATION_MODEL", "UVR-MDX-NET-Inst_HQ_3.onnx"),
        ("ASR_COMPUTE_TYPE", "ASR_COMPUTE_ENV", "AUTO"),
    ],
)
def test_an_empty_setting_takes_its_default(name, attribute, default, empty):
    """An empty hwaccel made ffmpeg refuse every video, and an empty model name never loaded."""
    with reloaded_config({name: empty}) as config:
        assert getattr(config, attribute) == default


def test_an_empty_compute_type_is_resolved_like_auto():
    """It went to CTranslate2 as an empty string."""
    with reloaded_config({"ASR_DEVICE": "CPU", "ASR_COMPUTE_TYPE": ""}) as config:
        assert (config.COMPUTE_TYPE, config.COMPUTE_TYPE_SOURCE) == ("int8", "AUTO")


def test_a_set_value_is_kept_as_before():
    """Only an empty value changes."""
    given = {"FFMPEG_HWACCEL": "vaapi", "VOCAL_SEPARATION_MODEL": "Other.onnx", "ASR_COMPUTE_TYPE": "int8_float16"}
    with reloaded_config(given) as config:
        assert (config.FFMPEG_HWACCEL, config.VOCAL_SEPARATION_MODEL, config.ASR_COMPUTE_ENV) == ("vaapi", "Other.onnx", "INT8_FLOAT16")
