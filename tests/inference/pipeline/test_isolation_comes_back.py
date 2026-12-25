"""A card with no room for one job isolates again from the next job on."""

import sys

import pytest

from modules.core import utils
from modules.inference.pipeline import openvino_resolver, preprocessing
from tests.inference.pipeline import failing_separator

_PROVIDERS = ("OpenVINOExecutionProvider", "CPUExecutionProvider")


@pytest.fixture(name="isolate")
def fixture_isolate(monkeypatch):
    """Isolate two films on an Intel GPU, the first with no room on ``full``: where each ran, and whether the first one's model stayed."""
    failing_separator.install(monkeypatch.setattr, lambda name, module: monkeypatch.setitem(sys.modules, name, module), _PROVIDERS)

    def isolate(devices, full, unit="GPU"):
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
        manager = preprocessing.PreprocessingManager({"id": unit, "type": "GPU", "name": "Intel"})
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


_TWO_CARDS = ["CPU", "GPU", "GPU.0", "GPU.1", "NPU"]


def test_the_same_card_under_its_other_name_keeps_the_model(isolate):
    """GPU and GPU.0 are one card, so the next job needs no new load."""
    assert isolate(_TWO_CARDS, {"GPU"}) == (["GPU.0", "GPU.0"], True)


@pytest.mark.parametrize(("full", "instead"), [({"GPU", "GPU.0"}, "GPU.1"), ({"GPU", "GPU.0", "GPU.1"}, "NPU")])
def test_the_other_card_has_it_for_one_job(isolate, full, instead):
    """It has a unit of its own, which would find it occupied from then on."""
    assert isolate(_TWO_CARDS, full) == ([instead, "GPU"], False)


def test_the_second_cards_unit_comes_back_to_it(isolate):
    """GPU alone is the first card."""
    assert isolate(_TWO_CARDS, {"GPU.1"}, unit="GPU.1") == (["GPU", "GPU.1"], False)
