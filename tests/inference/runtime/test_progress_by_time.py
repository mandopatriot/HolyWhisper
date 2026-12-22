"""The bar gives each stage its share of the time, never goes back, and leaves 100 to the end of the job."""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.api.routes import asr
from modules.core import utils
from modules.inference import scheduler
from modules.inference.pipeline import language_detection
from modules.inference.pipeline.preprocessing import helpers
from modules.inference.runtime import run_decoding

DETECTED = "Inference (3/3 segments)"
CONSUME = {
    "task": "transcribe",
    "diarize": False,
    "min_speakers": None,
    "max_speakers": None,
    "hf_token": None,
    "unit_id": "CPU",
    "processed_path": "stem.wav",
    "preemption_check": lambda: None,
}


@pytest.fixture(name="shown")
def _shown():
    """A registered task on this thread; calling the fixture reads its percentage."""
    utils.THREAD_CONTEXT.reset()
    utils.THREAD_CONTEXT.task_id = "bar"
    scheduler.STATE.task_registry["bar"] = {"task_id": "bar", "progress": 0, "stage": "", "status": "active"}
    yield lambda: scheduler.STATE.task_registry["bar"]["progress"]
    scheduler.STATE.task_registry.pop("bar", None)
    utils.THREAD_CONTEXT.reset()


def _isolate(chunks, shown):
    """The chunk updates a separation of ``chunks`` ten-minute chunks makes, and the bar after each."""
    utils.THREAD_CONTEXT.uvr_scheduler = helpers.progress_target()
    utils.THREAD_CONTEXT.uvr_chunk_paths_len, utils.THREAD_CONTEXT.uvr_chunk_index = chunks, 0
    utils.THREAD_CONTEXT.uvr_audio_dur, utils.THREAD_CONTEXT.uvr_chunk_duration = 600.0 * chunks, 600
    seen = []
    for _ in range(chunks):
        helpers._update_chunk_progress_start(SimpleNamespace())
        helpers._update_chunk_progress_end(SimpleNamespace())
        seen.append(shown())
    return seen


def _decode(shown, ends, duration=1000.0):
    """The bar after each segment of a whole-file decode whose segments end at ``ends``."""
    seen = []

    def segments():
        for end in ends:
            yield SimpleNamespace(start=end - 1.0, end=end, text="line", words=None)
            seen.append(shown())

    model = mock.MagicMock()
    model.transcribe.return_value = (segments(), SimpleNamespace(duration=duration, language="en", language_probability=1.0))
    run_decoding.decode(model, "stem.wav", [], options={"language": "en"}, consume=CONSUME)
    return seen


@pytest.fixture(name="detector")
def _detector(monkeypatch):
    """A model manager whose detection of three windows counts to 95, as the real one's does."""
    monkeypatch.setattr(language_detection, "_prepare_montage", lambda *_a: "montage.wav")
    monkeypatch.setattr(language_detection, "_generate_sampling_tasks", lambda *_a: [0, 1, 2])
    monkeypatch.setattr(language_detection.config, "ENABLE_LD_PREPROCESSING", False)
    monkeypatch.setattr(language_detection.utils, "get_audio_duration", lambda _p: 1000.0)
    manager = mock.MagicMock()
    manager.model_lock_ctx.return_value.__enter__.return_value = (mock.MagicMock(), "CPU")
    manager.run_batch_language_detection_direct.side_effect = lambda *_a: scheduler.update_task_progress(95, DETECTED) or []
    return manager


def test_isolation_fills_its_share_and_the_decode_climbs_from_there(shown):
    """Isolation is over half of the job's time; the decode moves with the audio from there and stops short of 100."""
    isolation = _isolate(4, shown)
    decode = _decode(shown, [10.0, 500.0, 1000.0])

    assert isolation == [18, 32, 46, 60]
    assert decode == [60, 77, 95]


def test_a_decode_without_isolation_uses_the_whole_bar(shown):
    """Nothing before it took time, so the decode starts from the bottom."""
    assert _decode(shown, [100.0, 500.0, 900.0]) == [9, 47, 85]


def test_detection_after_isolation_leaves_the_percentage_to_the_job(shown, detector):
    """Detection's own count to 95 used to leave the bar there for the whole decode."""
    _isolate(2, shown)
    language_detection.run_voting_detection_on_isolated("stem.wav", mock.MagicMock(), detector)

    assert shown() == 60
    assert scheduler.STATE.task_registry["bar"]["stage"] == DETECTED
    assert _decode(shown, [500.0]) == [77]


def test_detection_before_a_transcription_leaves_the_percentage_to_the_job(shown, detector, monkeypatch):
    """The same without isolation, where the route detects the language first."""
    monkeypatch.setattr(asr, "_check_preemption", lambda: None)
    monkeypatch.setattr(asr, "model_manager", detector)
    asr._detect_lang_if_needed(None, "audio.wav")

    assert shown() == 0
    assert scheduler.STATE.task_registry["bar"]["stage"] == DETECTED


def test_a_detection_request_still_counts_for_itself(shown, detector):
    """Outside a transcription, detection's percentage is the job's."""
    language_detection.run_voting_detection("audio.wav", detector)
    assert shown() == 95
