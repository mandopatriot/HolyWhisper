"""A number setting that is empty or unreadable warns and uses its default, instead of stopping the server.

``ASR_THREADS=`` in a .env file, or a typing mistake in one, used to end in a ValueError while the
settings were being read, and with a restart policy the container then started over and over.
"""

import importlib.util
import logging
import os
from unittest import mock

import pytest

_CONFIG = "modules.core.config"
_SEGMENTS = "modules.core.config_segmentation"

#: module, setting, the name it is read into, default
_NUMBERS = [
    (_CONFIG, "CPU_CORE_LIMIT", "CPU_CORE_LIMIT", 4),
    (_CONFIG, "MODEL_IDLE_TIMEOUT", "MODEL_IDLE_TIMEOUT", 300),
    (_CONFIG, "ASR_BEAM_SIZE", "DEFAULT_BEAM_SIZE", 5),
    (_CONFIG, "TELEMETRY_RETENTION_HOURS", "TELEMETRY_RETENTION_HOURS", 24),
    (_CONFIG, "LOG_RETENTION_DAYS", "LOG_RETENTION_DAYS", 7),
    (_CONFIG, "UVR_CHUNK_DURATION", "UVR_CHUNK_DURATION", 600),
    (_CONFIG, "INTEL_ASR_CHUNK_DURATION", "INTEL_ASR_CHUNK_DURATION", 300),
    (_CONFIG, "VAD_MIN_SILENCE_DURATION_MS", "VAD_MIN_SILENCE_DURATION_MS", 500),
    (_CONFIG, "ASR_THREADS", "DEFAULT_WHISPER_THREADS", 4),
    (_CONFIG, "ASR_PREPROCESS_THREADS", "PREPROCESS_THREADS_ENV", 4),
    (_CONFIG, "FFMPEG_THREADS", "FFMPEG_THREADS", 1),
    (_CONFIG, "HALLUCINATION_REPETITION_THRESHOLD", "HALLUCINATION_REPETITION_THRESHOLD", 3),
    (_CONFIG, "SUBTITLE_PROMO_DURATION", "SUBTITLE_PROMO_DURATION", 3.0),
    (_SEGMENTS, "SEGMENT_SPLIT_MIN_SILENCE_MS", "SEGMENT_SPLIT_MIN_SILENCE_MS", 250),
    (_SEGMENTS, "SEGMENT_SPLIT_PAD_MS", "SEGMENT_SPLIT_PAD_MS", 200),
    (_SEGMENTS, "SEGMENT_FIRST_MIN_REGIONS", "SEGMENT_FIRST_MIN_REGIONS", 2),
    (_SEGMENTS, "SEGMENT_CLIP_MERGE_GAP_SEC", "SEGMENT_CLIP_MERGE_GAP_SEC", 0.3),
    (_SEGMENTS, "SEGMENT_RUN_MIN_SWITCH_SEC", "SEGMENT_RUN_MIN_SWITCH_SEC", 3.0),
    (_SEGMENTS, "SEGMENT_RUN_MIN_SWITCH_SHARE", "SEGMENT_RUN_MIN_SWITCH_SHARE", 0.2),
    ("modules.inference.engines.isolated_engine", "ASR_WORKER_CALL_TIMEOUT_SEC", "_CALL_TIMEOUT_SEC", 1800.0),
]


def _read(module: str, name: str):
    """What a fresh copy of the module reads for the name; the imported module stays as it is."""
    spec = importlib.util.find_spec(module)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return vars(copy)[name]


@pytest.mark.parametrize("raw", ["", "0.85"])
def test_a_removed_setting_is_only_reported_when_it_is_set(raw, caplog):
    """Compose files hand over empty values, which nobody needs to hear about."""
    with mock.patch.dict(os.environ, {"HALLUCINATION_SILENCE_THRESHOLD": raw}), caplog.at_level(logging.WARNING):
        _read("modules.core.config_loop_guards", "HALLUCINATION_COMPRESSION_RATIO")
    assert ("HALLUCINATION_SILENCE_THRESHOLD was removed in 2.2" in caplog.text) == bool(raw)


@pytest.mark.parametrize(("setting", "default"), [("LD_VAD_THRESHOLD", 0.3), ("LD_MIN_CONFIDENCE", 0.5)])
def test_a_probability_over_one_warns_and_uses_the_default(setting, default, caplog):
    """A percentage such as 50 found no speech or let no sample vote. One below 0 still works like 0."""
    with caplog.at_level(logging.WARNING, logger="modules.core.config_paths"):
        for raw, expected in (("", default), ("0", 0.0), ("0.6", 0.6), ("1", 1.0), ("-1", -1.0)):
            with mock.patch.dict(os.environ, {setting: raw}):
                assert _read(_CONFIG, setting) == expected
        assert setting not in caplog.text
        for raw, reason in (("50", "is outside the usable range"), ("abc", "is not a number")):
            with mock.patch.dict(os.environ, {setting: raw}):
                assert _read(_CONFIG, setting) == default
            assert f"{setting}='{raw}' {reason}" in caplog.text


@pytest.mark.parametrize(("module", "setting", "name", "default"), _NUMBERS, ids=[row[1] for row in _NUMBERS])
def test_a_bad_number_uses_the_default_and_a_good_one_still_counts(module, setting, name, default, caplog):
    """Empty and misspelled values give the default, a misspelled one is logged, and a real value is used."""
    with caplog.at_level(logging.WARNING, logger="modules.core.config_paths"):
        with mock.patch.dict(os.environ, {setting: ""}):
            assert _read(module, name) == default
        assert setting not in caplog.text, "an empty value is a normal way to leave a setting alone"
        with mock.patch.dict(os.environ, {setting: "abc"}):
            assert _read(module, name) == default
        assert f"{setting}='abc' is not a number" in caplog.text
    with mock.patch.dict(os.environ, {setting: "2"}):
        value = _read(module, name)
    assert (value, type(value)) == (2, type(default))


@pytest.mark.parametrize("kind", ["CUDA", "GPU", "NPU", "AMD", "CPU"])
def test_a_misspelled_unit_limit_is_logged(kind, caplog):
    """A MAX_*_UNITS that is no number, ALL or AUTO gives the default of 1 with a warning, an empty one without."""
    with caplog.at_level(logging.WARNING, logger="modules.core.config_helpers"):
        for value, limit in (("", 1), ("all", 999), ("2", 2)):
            with mock.patch.dict(os.environ, {f"MAX_{kind}_UNITS": value}):
                assert _read(_CONFIG, f"MAX_{kind}") == limit
        assert "_UNITS=" not in caplog.text
        with mock.patch.dict(os.environ, {f"MAX_{kind}_UNITS": "two"}):
            assert _read(_CONFIG, f"MAX_{kind}") == 1
    assert f"MAX_{kind}_UNITS='TWO' is not a whole number, ALL or AUTO; using the default 1." in caplog.text
