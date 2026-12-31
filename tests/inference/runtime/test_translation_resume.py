"""A translation on large-v3 that pauses for a language detection goes on with large-v3.

The worker returns whatever engine is loaded under a unit's name. Once it had been recycled, a detection
that got the unloaded turbo from the pool loaded turbo under that name, and the paused translation went on
with it: the rest of the subtitles came back in the spoken language.

The jobs, the scheduler and the worker process are the real ones; only the engines are fakes that answer
with the name of their model (translation_worker_fixtures).
"""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config, config_intel, utils
from modules.inference import scheduler
from modules.inference.engines import isolated_engine, worker_channel
from modules.inference.runtime import gap_filling, model_manager, resumable_decode, translation_swap
from modules.inference.stopping import JobAbandoned
from tests.inference.runtime import translation_worker_fixtures
from tests.polling_helpers import poll_until

UNIT = {"id": "GPU", "type": "GPU", "name": "Arc A380"}


@pytest.fixture(autouse=True)
def _one_turbo_gpu(monkeypatch, tmp_path):
    """A host whose one unit runs turbo on INTEL-WHISPER, with large-v3 already downloaded."""
    monkeypatch.setattr(config, "HARDWARE_UNITS", [UNIT])
    monkeypatch.setattr(config, "ASR_ENGINE", "INTEL-WHISPER")
    monkeypatch.setattr(config, "OV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "engine_for_unit", lambda unit: "INTEL-WHISPER")
    monkeypatch.setattr(config, "model_id_for_engine", lambda engine: "/m/whisper-openvino-turbo")
    monkeypatch.setattr(translation_swap.model_provisioning, "ensure_openvino_whisper", lambda path: True)
    monkeypatch.setattr(model_manager.preprocessing, "create_manager", lambda unit: SimpleNamespace(lock=threading.Lock()))
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())


@pytest.fixture(name="worker")
def _worker(monkeypatch):
    """The engines in a worker process, recycled after every finished request with word timestamps."""
    channel = worker_channel.WorkerChannel(translation_worker_fixtures.worker_main, name="t", log_tag="T", call_timeout_sec=30.0)
    monkeypatch.setattr(config, "ISOLATE_ENGINES", True)
    monkeypatch.setattr(config_intel, "INTEL_WORKER_RECYCLE_REQUESTS", 1)
    monkeypatch.setattr(isolated_engine, "channel_for", lambda key: channel)
    yield channel
    channel.shutdown()


@pytest.fixture(name="in_process")
def _in_process(monkeypatch):
    """The engines in the server's own process (ASR_ISOLATE_ENGINES=0)."""
    monkeypatch.setattr(config, "ISOLATE_ENGINES", False)
    monkeypatch.setattr(model_manager.engine_factory, "create_engine", translation_worker_fixtures.NamedEngine)


def _detect(answers, during=lambda: None):
    """A client's language detection: it takes the unit from a running job, and calls ``during`` while it has it."""
    utils.THREAD_CONTEXT.reset()
    model_manager.increment_active_session()
    try:
        with model_manager.early_task_registration(task_type="Language Detection", is_priority=True):
            model_manager.wait_for_priority()
            with model_manager.model_lock_ctx() as (model, _):
                during()
                answers.append(model.detect_language("other.wav")[0])
    finally:
        model_manager.decrement_active_session()


def _cut(path, start, length):
    """The name of the file a skipped line is cut into."""
    return f"{start:.0f}s"


def _translate(monkeypatch, answers, *, during=lambda: None, before=lambda: None, cut=_cut):
    """A translation of a film whose first decode skips the lines at 30 s and 50 s, with a detection in between.

    The detection asks for the unit after that decode, so the job pauses before the first of the two lines.
    ``before`` is called in the job just before that pause, ``during`` in the detection while the job waits,
    ``cut`` after it, for each line. Returns the translation's lines; the detection's answer goes into ``answers``.
    """
    detection = threading.Thread(target=_detect, args=(answers, during), daemon=True)

    def _samples(path, **_how):
        detection.start()
        assert poll_until(resumable_decode.preemption_pending), "the detection never asked for the unit"
        before()
        return path

    speech = [{"start": 0.0, "end": 10.0}, {"start": 30.0, "end": 40.0}, {"start": 50.0, "end": 60.0}]
    monkeypatch.setattr(gap_filling.vad, "decode_audio", _samples)
    monkeypatch.setattr(gap_filling.vad, "get_speech_timestamps", lambda *_samples, **_options: speech)
    monkeypatch.setattr(gap_filling.vad, "extract_slice_to_file", cut)
    model_manager.increment_active_session()
    try:
        with model_manager.early_task_registration(filename="film"):
            result = model_manager.run_transcription("film", "de", "translate", word_timestamps=True)
    finally:
        model_manager.decrement_active_session()
        detection.join(timeout=30)
        assert not detection.is_alive(), "the detection never finished"
    return [line["text"] for line in result["segments"]]


def _next_job():
    """The model the unit's next job runs on."""
    with model_manager.model_lock_ctx() as (model, _):
        return model.detect_language("next")[0]


ON_LARGE_V3 = ["film on large-v3", "30s on large-v3", "50s on large-v3"]


def test_a_paused_translation_goes_on_with_large_v3(worker, monkeypatch):
    """The worker was recycled before the pause, so the detection is the one that loads a model again."""
    answers, started_over = [], []
    lines = _translate(monkeypatch, answers, before=lambda: started_over.append(worker.generation()))
    assert started_over == [1], "the worker was recycled before the pause"
    assert lines == ON_LARGE_V3
    assert answers == ["large-v3"], "the detection used the engine the unit holds"
    assert _next_job() == "turbo"


@pytest.mark.usefixtures("in_process")
def test_a_detection_during_a_translation_works_without_a_worker(monkeypatch):
    """With ASR_ISOLATE_ENGINES=0 the detection got the unloaded turbo itself, and failed."""
    answers = []
    assert _translate(monkeypatch, answers) == ON_LARGE_V3
    assert answers == ["large-v3"]
    assert _next_job() == "turbo"


@pytest.mark.usefixtures("worker")
def test_a_translation_that_fails_after_the_pause_leaves_turbo(monkeypatch):
    """The unit is back on its own model for the next job."""
    answers = []
    with pytest.raises(MemoryError):
        _translate(monkeypatch, answers, cut=mock.Mock(side_effect=MemoryError))
    assert answers == ["large-v3"]
    assert _next_job() == "turbo"


@pytest.mark.usefixtures("worker")
@pytest.mark.parametrize(("moment", "answer"), [("before", "turbo"), ("during", "large-v3")])
def test_a_translation_whose_client_leaves_around_the_pause_leaves_turbo(monkeypatch, moment, answer):
    """The job stops at its next check. The detection has a model either way: before the pause it waits for turbo."""
    utils.THREAD_CONTEXT.client_gone = threading.Event()
    answers = []
    with pytest.raises(JobAbandoned):
        _translate(monkeypatch, answers, **{moment: utils.THREAD_CONTEXT.client_gone.set})
    utils.THREAD_CONTEXT.client_gone = None  # the next job has a client of its own
    assert answers == [answer]
    assert _next_job() == "turbo"
