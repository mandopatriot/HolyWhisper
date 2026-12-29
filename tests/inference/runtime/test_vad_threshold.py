"""INTEL_VAD_THRESHOLD reaches every speech-detection step of an INTEL-WHISPER request, and only those."""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config, config_intel, utils
from modules.inference.runtime import concurrency, decode_options, vad_threshold


@pytest.fixture(autouse=True)
def _fresh_context(monkeypatch):
    utils.THREAD_CONTEXT.reset()
    monkeypatch.setattr(config, "VAD_THRESHOLD", 0.5)
    monkeypatch.setattr(config_intel, "INTEL_VAD_THRESHOLD", 0.3)
    monkeypatch.setattr(vad_threshold, "cpu_turbo_default", lambda: False)  # a GPU host unless a test says otherwise
    yield
    utils.THREAD_CONTEXT.reset()


@pytest.mark.parametrize(
    ("engine", "expected"),
    [("INTEL-WHISPER", 0.3), ("FASTER-WHISPER", 0.5), ("PARAKEET", 0.5), ("", 0.5)],
)
def test_each_engine_gets_its_threshold(engine, expected):
    assert vad_threshold.for_engine(engine) == expected


def test_outside_a_request_it_is_vad_threshold():
    assert vad_threshold.current() == 0.5


def test_the_model_serving_the_request_sets_it():
    vad_threshold.use_for(SimpleNamespace(engine_type="INTEL-WHISPER"))
    assert vad_threshold.current() == 0.3
    vad_threshold.use_for(SimpleNamespace(engine_type="FASTER-WHISPER"))
    assert vad_threshold.current() == 0.5


def test_a_new_request_starts_from_vad_threshold():
    vad_threshold.use_for(SimpleNamespace(engine_type="INTEL-WHISPER"))
    utils.THREAD_CONTEXT.reset()
    assert vad_threshold.current() == 0.5


def test_the_decode_options_carry_the_requests_threshold():
    vad_threshold.use_for(SimpleNamespace(engine_type="INTEL-WHISPER"))
    options = decode_options.for_decode({"language": "en", "task": "transcribe"}, False)
    assert options["vad_parameters"]["threshold"] == 0.3


def test_taking_a_unit_sets_the_threshold_of_its_engine():
    """model_lock_ctx's unit set-up records the engine of the model it hands out."""
    unit = {"id": "GPU.0", "type": "GPU", "name": "Arc"}
    manager = SimpleNamespace(
        MODEL_POOL={"GPU.0": SimpleNamespace(engine_type="INTEL-WHISPER")},
        PREPROCESSOR_POOL={"GPU.0": object()},
        init_unit=mock.Mock(),
        bring_back=mock.Mock(),
    )
    with (
        mock.patch.dict("sys.modules", {"modules.inference.runtime.model_manager": manager}),
        mock.patch.object(concurrency.scheduler, "update_task_metadata"),
    ):
        concurrency._initialize_unit_model_and_preprocessor(unit)
    assert vad_threshold.current() == 0.3
    manager.init_unit.assert_not_called()
    manager.bring_back.assert_called_once_with(unit)


@pytest.mark.parametrize("engine", ["INTEL-WHISPER", "FASTER-WHISPER"])
def test_the_speech_check_region_splitting_and_resume_use_the_requests_threshold(monkeypatch, engine):
    """Each one runs Silero at the threshold of the engine serving the request."""
    from modules.core import config_speech_check
    from modules.inference.pipeline import speech_check
    from modules.inference.runtime import resumable_decode, speech_clips

    vad_threshold.use_for(SimpleNamespace(engine_type=engine))
    detect = mock.Mock(return_value=[])
    for module in (speech_check, speech_clips, resumable_decode):
        monkeypatch.setattr(module.vad, "get_speech_timestamps_from_path", detect)
    monkeypatch.setattr(config_speech_check, "SPEECH_CHECK", True)
    monkeypatch.setattr(speech_clips, "_clipping_applies", lambda _follows: True)

    speech_check.drop_unspoken_stock_phrases([{"start": 0.0, "end": 1.0, "text": "you"}], "/a.wav")
    speech_clips.regions_for("/a.wav", True)
    resumable_decode._speech_after("/a.wav", 10.0, 60.0)

    expected = 0.3 if engine == "INTEL-WHISPER" else 0.5
    assert [call.args[1] for call in detect.call_args_list] == [expected] * 3


@pytest.mark.parametrize(("engine", "expected"), [("FASTER-WHISPER", 0.3), ("INTEL-WHISPER", 0.3), ("PARAKEET", 0.5)])
def test_the_cpu_turbo_default_gives_faster_whisper_0_3(monkeypatch, engine, expected):
    """FASTER-WHISPER under the CPU turbo default gets 0.3, the pair measured on five CPU titles."""
    monkeypatch.setattr(vad_threshold, "cpu_turbo_default", lambda: True)
    assert vad_threshold.for_engine(engine) == expected


@pytest.mark.parametrize(
    ("environ", "engine", "device", "turbo"),
    [
        ({}, "FASTER-WHISPER", "CPU", True),
        ({"VAD_THRESHOLD": ""}, "FASTER-WHISPER", "CPU", True),  # compose forwards an empty value
        ({"VAD_THRESHOLD": "0.5"}, "FASTER-WHISPER", "CPU", False),  # a set threshold wins
        ({"ASR_MODEL": "Systran/faster-whisper-large-v3"}, "FASTER-WHISPER", "CPU", False),  # not the turbo default
        ({}, "FASTER-WHISPER", "CUDA", False),
        ({}, "INTEL-WHISPER", "CPU", False),
    ],
)
def test_cpu_turbo_default_follows_the_turbo_rule_and_an_unset_threshold(monkeypatch, environ, engine, device, turbo):
    """The same condition as the turbo weights, and only while VAD_THRESHOLD is unset or empty."""
    monkeypatch.undo()
    for name in ("VAD_THRESHOLD", "ASR_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(config, "ASR_ENGINE", engine)
    monkeypatch.setattr(config, "DEVICE", device)
    assert vad_threshold.cpu_turbo_default() is turbo
