"""A card with no room for one job isolates again from the next job on."""

import sys

import pytest

from modules.core import utils
from modules.inference.pipeline import openvino_resolver, preprocessing
from tests.inference.pipeline import failing_separator

_PROVIDERS = ("OpenVINOExecutionProvider", "CPUExecutionProvider")


@pytest.fixture(name="isolate")
def fixture_isolate(monkeypatch):
    """Isolate a film on the Intel GPU of a host whose OpenVINO has ``devices`` and no room on ``full``: where it ran, per job."""
    failing_separator.install(monkeypatch.setattr, lambda name, module: monkeypatch.setitem(sys.modules, name, module), _PROVIDERS)

    def isolate(devices, full):
        ran = []

        def step(separator, name):
            options = utils.THREAD_CONTEXT.ov_options or {}
            if name == "load":
                separator.where = options.get("device_type") if separator.onnx_execution_provider[0] == _PROVIDERS[0] else "CPU"
                if separator.where in full:
                    raise failing_separator.ERRORS["onnxruntime"]()
                return
            ran.append(separator.where)
            with open(f"{separator.output_dir}/stem_(Vocals).wav", "wb") as stem:
                stem.write(b"RIFF")

        monkeypatch.setattr(getattr(failing_separator, "_Separator"), "_run", step)
        monkeypatch.setattr(openvino_resolver, "get_available_openvino_devices", lambda: devices)
        monkeypatch.setattr(preprocessing, "_get_available_openvino_devices", lambda: devices)
        manager = preprocessing.PreprocessingManager({"id": "GPU", "type": "GPU", "name": "Intel"})
        manager.preprocess_audio("film.wav", force=True)
        kept = manager.separator is not None
        full.clear()
        manager.preprocess_audio("film.wav", force=True)
        return ran, kept

    return isolate


@pytest.mark.parametrize(("devices", "instead"), [(["CPU", "GPU", "NPU"], "NPU"), (["CPU", "GPU"], "CPU")])
def test_another_device_has_it_for_one_job(isolate, devices, instead):
    """The NPU is slower, and it was kept for every job after that moment."""
    assert isolate(devices, {"GPU"}) == ([instead, "GPU"], False)


def test_the_same_card_under_its_other_name_keeps_the_model(isolate):
    """GPU and GPU.0 are one card, so the next job needs no new load."""
    assert isolate(["CPU", "GPU", "GPU.0"], {"GPU"}) == (["GPU.0", "GPU.0"], True)
