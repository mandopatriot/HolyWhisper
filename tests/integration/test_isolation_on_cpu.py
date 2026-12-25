"""An isolation that its card can't do runs on the processor, where a film can take hours. The job says so, and why."""

import io
import multiprocessing
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.api.routes import asr
from modules.core import utils
from modules.inference import scheduler
from modules.inference.engines import worker_channel
from modules.inference.pipeline import preprocessing, preprocessing_worker
from modules.inference.pipeline.preprocessing import isolated, stems
from modules.inference.runtime import model_manager, resumable_decode
from tests.inference.pipeline import failing_separator

CARD = {"id": "cuda:0", "type": "CUDA", "name": "NVIDIA RTX"}
PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")


@pytest.fixture(name="card", params=[False, True], ids=["worker process", "server process"])
def fixture_card(request, monkeypatch):
    """The card's real separator manager, in the server's process or behind a real worker process."""
    failing_separator.install(monkeypatch.setattr, lambda name, module: monkeypatch.setitem(sys.modules, name, module), providers=PROVIDERS)
    monkeypatch.setenv(failing_separator.PROVIDERS, " ".join(PROVIDERS))
    monkeypatch.setattr(preprocessing_worker, "worker_main", failing_separator.worker_main)
    monkeypatch.setattr(preprocessing.config, "ISOLATE_PREPROCESSING", not request.param)
    model_manager.PREPROCESSOR_POOL["CPU"] = preprocessing.create_manager(CARD)
    yield model_manager.PREPROCESSOR_POOL["CPU"]
    isolated.shutdown_all()


@pytest.fixture(name="ask")
def fixture_ask(monkeypatch, tmp_path):
    """Send a film. Gives its finished job, with what the job said while it was still running."""
    mix = tmp_path / "mix.wav"
    mix.write_bytes(b"RIFF")
    running = []

    def _transcribe(_path, **_kwargs):
        running.append([task.get("isolation") for task in scheduler.STATE.task_registry.values()])
        info = SimpleNamespace(language="en", language_probability=0.9, duration=40.0)
        return [SimpleNamespace(start=0.0, end=1.0, text=" Hello there", words=None)], info

    engine = mock.Mock(engine_type="INTEL-WHISPER", model_id="m")
    engine.transcribe.side_effect = _transcribe
    model_manager.MODEL_POOL["CPU"] = engine
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr(utils, "convert_to_wav", lambda *_args, **_kwargs: str(mix))
    monkeypatch.setattr(model_manager.speech_check, "drop_unspoken_stock_phrases", lambda segments, _path: segments)
    app = FastAPI()
    app.include_router(asr.router)

    def _ask():
        upload = {"audio_file": ("film.wav", io.BytesIO(b"RIFF" + b"\x00" * 40))}
        answer = TestClient(app).post("/asr", params={"language": "en", "clean_audio": "true"}, files=upload)
        assert (answer.status_code, "Hello there" in answer.text) == (200, True), answer.text
        return scheduler.history_manager.get_history()[0], running.pop()

    return _ask


@pytest.mark.usefixtures("card")
@pytest.mark.parametrize("step", ["load", "separation"])
def test_the_job_says_that_the_card_was_full(ask, monkeypatch, step):
    """While it runs and in the history. The next film is isolated on the card again, and its job says nothing."""
    monkeypatch.setenv(failing_separator.SETTING, f"onnxruntime {step} CUDA")
    job, running = ask()
    assert (job["status"], job["isolation"], job["isolation_cpu_reason"]) == ("completed", "cpu", "NVIDIA RTX ran out of memory")
    assert running == ["cpu"] and "isolation_skip_reason" not in job
    monkeypatch.setenv(failing_separator.SETTING, "no no no")
    isolated.shutdown_all()  # a worker keeps the setting it started with
    job, running = ask()
    assert (job["status"], job.get("isolation"), running) == ("completed", None, [None])


@pytest.mark.parametrize("card", [True], indirect=True)
def test_a_processor_that_fails_too_is_a_skipped_isolation(card, ask, monkeypatch):
    """The film is transcribed with its original sound then, and that is what counts."""
    monkeypatch.setenv(failing_separator.SETTING, "memory separation CPU")
    failing_separator.fail_first(card, RuntimeError("the card failed"))
    job, _running = ask()
    assert (job["isolation"], job["isolation_skip_reason"]) == ("skipped", "separation failed (MemoryError)")


@pytest.mark.parametrize("card", [True], indirect=True)
def test_the_clip_for_the_language_says_nothing_about_the_film(card, monkeypatch):
    """It's half a minute, and it has a stage of its own."""
    told = mock.Mock()
    monkeypatch.setenv(failing_separator.SETTING, "onnxruntime load CUDA")
    monkeypatch.setattr(stems, "progress_target", lambda: told)
    card.preprocess_audio("clip.wav", force=True, stage="Vocal Isolation")
    told.update_task_metadata.assert_not_called()
    card.preprocess_audio("film.wav", force=True)
    told.update_task_metadata.assert_called_once_with(isolation="cpu", isolation_cpu_reason="NVIDIA RTX ran out of memory")


def test_another_error_is_named_by_its_kind():
    """The error's text can hold a path, so only the log has it."""
    assert stems.card_failed(None, "cuda:0", ValueError("/app/data/film.wav")) == "cuda:0 failed (ValueError)"


@pytest.mark.parametrize("card", [False], indirect=True, ids=["worker process"])
@pytest.mark.parametrize("ended", ["paused", "killed"])
def test_a_second_try_that_gets_the_card_takes_the_mark_back(card, monkeypatch, tmp_path, ended):
    """The first try ran on the processor and was given up, for a question or by Linux. The voice came from the card."""
    film = tmp_path / "film.wav"
    film.write_bytes(b"RIFF")
    monkeypatch.setenv(failing_separator.SETTING, "onnxruntime load CUDA")
    marks, given_up = {}, []

    def _room_on_the_card():
        monkeypatch.delenv(failing_separator.SETTING, raising=False)

    def _told(**fields):
        marks.update(fields)
        if ended == "killed" and fields.get("isolation") == "cpu" and not given_up:
            given_up.append(ended)
            _room_on_the_card()
            for child in multiprocessing.active_children():
                child.kill()
                child.join()
            raise worker_channel.WorkerError("the worker ended")  # its answer may have been in the pipe already

    def _question():
        return ended == "paused" and marks.get("isolation") == "cpu" and not given_up and not given_up.append(ended)

    def _answered():
        _room_on_the_card()
        isolated.shutdown_all()  # a worker keeps the setting it started with

    monkeypatch.setattr(scheduler, "update_task_metadata", _told)
    monkeypatch.setattr(resumable_decode, "preemption_pending", _question)
    resumable_decode.separate(card, str(film), force=True, stage=stems.FILM_STAGE, preemption_check=_answered)
    assert given_up == [ended]
    assert (marks["isolation"], marks["isolation_cpu_reason"]) == (None, None)
