"""An error in the vocal separation costs the request its isolation and not its subtitle."""

from __future__ import annotations

import io
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.api.routes import asr
from modules.core import utils
from modules.inference import scheduler, stopping
from modules.inference.pipeline import preprocessing, preprocessing_worker
from modules.inference.pipeline.preprocessing import isolated, stems
from modules.inference.runtime import model_manager, resumable_decode
from tests.inference.pipeline import failing_separator

CPU = {"id": "CPU", "type": "CPU", "name": "Host CPU"}
CARD = {"id": "cuda:0", "type": "CUDA", "name": "NVIDIA"}


def _install(monkeypatch, **settings):
    failing_separator.install(monkeypatch.setattr, lambda name, module: monkeypatch.setitem(sys.modules, name, module), **settings)


@pytest.fixture(name="in_process", params=[False, True], ids=["worker process", "server process"])
def fixture_in_process(request, monkeypatch):
    """The unit's real separator manager, in the server's process or behind a real worker process."""
    _install(monkeypatch)
    monkeypatch.setattr(preprocessing_worker, "worker_main", failing_separator.worker_main)
    monkeypatch.setattr(preprocessing.config, "ISOLATE_PREPROCESSING", not request.param)
    model_manager.PREPROCESSOR_POOL["CPU"] = preprocessing.create_manager(CPU)
    yield request.param
    isolated.shutdown_all()


@pytest.mark.parametrize("step", ["load", "separation"])
@pytest.mark.parametrize("error", ["onnxruntime", "memory"])
def test_the_client_gets_the_subtitle_of_the_original_sound(in_process, monkeypatch, tmp_path, error, step):
    """Not a 500, and /history says that the isolation was skipped."""
    monkeypatch.setenv(failing_separator.SETTING, f"{error} {step} any")
    mix = tmp_path / "mix.wav"
    mix.write_bytes(b"RIFF")
    segment = SimpleNamespace(start=0.0, end=1.0, text=" Hello there", words=None)
    info = SimpleNamespace(language="en", language_probability=0.9, duration=40.0)
    engine = mock.Mock(engine_type="INTEL-WHISPER", model_id="m")
    engine.transcribe.return_value = ([segment], info)
    model_manager.MODEL_POOL["CPU"] = engine
    scheduler.STATE.engine_initialized = True
    app = FastAPI()
    app.include_router(asr.router)
    with (
        mock.patch.object(utils, "convert_to_wav", return_value=str(mix)),
        mock.patch.object(model_manager.speech_check, "drop_unspoken_stock_phrases", side_effect=lambda segments, _path: segments),
    ):
        upload = {"audio_file": ("film.wav", io.BytesIO(b"RIFF" + b"\x00" * 40))}
        answer = TestClient(app).post("/asr", params={"language": "en", "clean_audio": "true"}, files=upload)
    assert (answer.status_code, "Hello there" in answer.text) == (200, True), answer.text
    assert engine.transcribe.call_args.args[0] == str(mix)
    record = scheduler.history_manager.get_history()[0]
    assert (record["status"], record["isolation"]) == ("completed", "skipped")


@pytest.fixture(name="card")
def fixture_card(monkeypatch):
    """The separator manager of an NVIDIA card, in this process."""
    _install(monkeypatch, providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    return preprocessing.PreprocessingManager(CARD)


@pytest.mark.parametrize("unit", [CARD, {"id": "GPU.0", "type": "GPU", "name": "Intel"}], ids=["NVIDIA", "Intel"])
def test_the_next_job_is_back_on_the_card(monkeypatch, unit):
    """The card was full when the model was loaded. That job isolates on the CPU, and its model isn't kept for the jobs after it."""
    provider = {"CUDA": "CUDA", "GPU": "OpenVINO"}[unit["type"]]
    _install(monkeypatch, providers=(f"{provider}ExecutionProvider", "CPUExecutionProvider"))
    manager = preprocessing.PreprocessingManager(unit)
    monkeypatch.setenv(failing_separator.SETTING, f"onnxruntime load {provider}")
    manager.preprocess_audio("film.wav", force=True)
    assert failing_separator.RAN[-2:] == [("load", "CPU"), ("separation", "CPU")]
    monkeypatch.setenv(failing_separator.SETTING, "no no no")
    failing_separator.RAN.clear()
    manager.preprocess_audio("film.wav", force=True)
    manager.preprocess_audio("film.wav", force=True)
    assert failing_separator.RAN == [("load", provider), ("separation", provider), ("separation", provider)]


def test_a_card_that_onnxruntime_has_no_provider_for_keeps_its_model(monkeypatch):
    """The CPU is all there is for it, so nothing is loaded again for each job."""
    _install(monkeypatch)
    manager = preprocessing.PreprocessingManager(CARD)
    manager.preprocess_audio("film.wav", force=True)
    manager.preprocess_audio("film.wav", force=True)
    assert failing_separator.RAN == [("load", "CPU"), ("separation", "CPU"), ("separation", "CPU")]


def test_a_full_card_gets_the_cpu_try(card, monkeypatch):
    """onnxruntime says so with its own Fail. The CPU separates the file, as after any RuntimeError."""
    monkeypatch.setenv(failing_separator.SETTING, "onnxruntime separation CUDA")
    assert card.preprocess_audio("mix.wav", force=True).endswith("stem_(Vocals).wav")
    assert failing_separator.RAN == [("load", "CUDA"), ("separation", "CUDA"), ("load", "CPU"), ("separation", "CPU")]
    assert stems.take_isolation_skip() is None


def test_a_model_that_does_not_load_on_the_card_is_loaded_on_the_cpu(card, monkeypatch):
    """The load has a CPU try of its own, and it takes onnxruntime's error now too."""
    monkeypatch.setenv(failing_separator.SETTING, "onnxruntime load CUDA")
    assert card.preprocess_audio("mix.wav", force=True).endswith("stem_(Vocals).wav")
    assert failing_separator.RAN == [("load", "CUDA"), ("load", "CPU"), ("separation", "CPU")]


def test_a_machine_without_memory_is_not_asked_for_more(card, monkeypatch, caplog):
    """No CPU try after a MemoryError: the original sound, and the reason for the job's task."""
    monkeypatch.setenv(failing_separator.SETTING, "memory separation any")
    assert card.preprocess_audio("mix.wav", force=True) == "mix.wav"
    assert failing_separator.RAN == [("load", "CUDA"), ("separation", "CUDA")]
    assert stems.take_isolation_skip() == "separation failed (MemoryError)"
    assert "Processing failed on cuda:0: Unable to allocate 1.18 GiB" in caplog.text


def test_a_cpu_try_that_runs_out_of_memory_ends_with_the_original_sound(card, monkeypatch):
    """The card failed for another reason, then the CPU try had no memory."""
    monkeypatch.setenv(failing_separator.SETTING, "memory separation CPU")
    failing_separator.fail_first(card, RuntimeError("the card failed"))
    assert card.preprocess_audio("mix.wav", force=True) == "mix.wav"
    assert stems.take_isolation_skip() == "separation failed (MemoryError)"


@pytest.mark.parametrize(
    "stopped_by",
    [vars(resumable_decode)["_PausePending"], vars(preprocessing_worker)["_Cancelled"], stopping.JobAbandoned],
    ids=["pause", "cancelled in the worker", "client gone or server stopping"],
)
def test_a_pause_a_cancel_and_a_stop_go_through_the_separation(card, stopped_by):
    """Each comes out of the callback in the middle of the separation, as itself: no CPU try and no skip."""
    raised = []

    def asks():
        # Only once: the handler of a failed separation asks again, which would hide that this one was taken for a failure.
        if ("separation", "CUDA") in failing_separator.RAN and not raised:
            raised.append(stopped_by)
            raise stopped_by

    with pytest.raises(stopped_by):
        card.preprocess_audio("mix.wav", force=True, yield_cb=asks)
    assert failing_separator.RAN == [("load", "CUDA"), ("separation", "CUDA")]
    assert stems.take_isolation_skip() is None
