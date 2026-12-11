"""intel_beam: a GPU beam-search failure falls back to greedy instead of failing the request."""

import importlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.inference.engines import intel_beam

_REMOTE = RuntimeError(
    "Exception from src/core/src/runtime/tensor.cpp:125:\nException from runtime/iremote_tensor.hpp:32:\nNot Implemented\n"
)
_BATCH = RuntimeError("Check 'batch_idx < batch' failed at sampler.cpp:55:\nLogits batch size doesn't match the number of beams\n")


def _engine(*effects):
    pipeline = mock.Mock()
    pipeline.generate.side_effect = list(effects)
    return SimpleNamespace(pipeline=pipeline, device="GPU")


@pytest.mark.parametrize("error", [_REMOTE, _BATCH], ids=["remote-tensor", "batch-mismatch"])
def test_a_known_beam_failure_is_retried_greedily(error, caplog):
    """Either GPU beam error: one warning, the chunk decoded greedily, the engine marked."""
    engine = _engine(error, "result")
    config = SimpleNamespace(num_beams=5, repetition_penalty=1.0)
    with mock.patch("modules.core.config_intel.INTEL_REPETITION_PENALTY", 1.15), caplog.at_level("WARNING"):
        assert intel_beam.generate(engine, "audio", config) == "result"
    assert (config.num_beams, config.repetition_penalty) == (1, 1.15)
    assert engine.beam_disabled is True
    assert engine.pipeline.generate.call_count == 2
    assert "decoding greedily from now on" in caplog.text


def test_an_unrelated_error_propagates():
    """Only the known beam failures are caught."""
    engine = _engine(RuntimeError("out of device memory"))
    with pytest.raises(RuntimeError, match="out of device memory"):
        intel_beam.generate(engine, "audio", SimpleNamespace(num_beams=5))
    assert not hasattr(engine, "beam_disabled")


def test_a_greedy_decode_error_propagates_even_with_a_marker():
    """A greedy decode has nothing to fall back to."""
    engine = _engine(_REMOTE)
    with pytest.raises(RuntimeError, match="iremote_tensor"):
        intel_beam.generate(engine, "audio", SimpleNamespace(num_beams=1))


def test_a_failing_greedy_retry_propagates():
    """If the greedy retry fails too, that error is the one raised."""
    engine = _engine(_BATCH, RuntimeError("second failure"))
    with pytest.raises(RuntimeError, match="second failure"):
        intel_beam.generate(engine, "audio", SimpleNamespace(num_beams=5, repetition_penalty=1.0))


def test_success_passes_straight_through():
    """No error, one call, nothing marked."""
    engine = _engine("ok")
    assert intel_beam.generate(engine, "audio", SimpleNamespace(num_beams=5)) == "ok"
    assert engine.pipeline.generate.call_count == 1
    assert not hasattr(engine, "beam_disabled")


@pytest.fixture(name="gpu_engine")
def fixture_gpu_engine(monkeypatch):
    """A GPU engine on mocked OpenVINO with the beam switch on."""
    monkeypatch.setitem(sys.modules, "openvino_genai", mock.MagicMock())
    module = importlib.reload(importlib.import_module("modules.inference.engines.intel_engine"))
    engine = module.IntelWhisperEngine("/path/to/model", "GPU")
    engine.pipeline.get_generation_config.return_value = SimpleNamespace()
    return engine


def test_engine_stays_greedy_after_a_beam_failure(gpu_engine):
    """Once marked, later configs on the same engine resolve to greedy even with the switch on."""
    with mock.patch("modules.core.config_intel.INTEL_GPU_BEAM_SEARCH", True):
        assert gpu_engine.prepare_gen_config("en", "transcribe", beam_size=5).num_beams == 5
        gpu_engine.beam_disabled = True
        config = gpu_engine.prepare_gen_config("en", "transcribe", beam_size=5)
    assert config.num_beams == 1
    assert config.repetition_penalty == pytest.approx(1.15)
