"""The sound tagger alongside vocal isolation: when it starts, who waits, pauses, failures and the request's end."""

import logging
import threading
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.core import config_sung, utils
from modules.inference.pipeline import early_tagging, sung_lines
from modules.inference.runtime import model_manager

MIX, STEM = "/tmp/mix.wav", "/tmp/stem.wav"
_STEPS = np.array([[0.6, 0.0], [0.01, 0.4], [0.02, 0.3], [0.5, 0.01]])
_GPU, _MODEL = SimpleNamespace(device_type="CUDA"), SimpleNamespace(engine_type="FASTER-WHISPER")


def _not_paused():
    return False


@pytest.fixture(autouse=True)
def _defaults():
    utils.THREAD_CONTEXT.request_json = {}
    utils.THREAD_CONTEXT.selective_isolation = None
    settings = {"SUNG_LINES": "auto", "SUNG_LINES_RECOVER": 0.1, "SUNG_LINES_RECOVER_SPEECH": 0.0, "SUNG_LINES_MIN_AUDIO_SEC": 600.0}
    with mock.patch.multiple(config_sung, SUNG_LINES_TAGGER_STEP_SEC=1.0, **settings), early_tagging.scope():
        yield
    utils.THREAD_CONTEXT.selective_isolation = None


@pytest.fixture(name="tags")
def _tags():
    """A 700 s file whose tags are _STEPS; the mock is the tagger."""
    with (
        mock.patch.object(sung_lines.utils, "get_audio_duration", return_value=700.0),
        mock.patch.object(sung_lines.vad, "decode_audio", return_value=np.zeros(700 * 16000, dtype=np.float32)),
        mock.patch.object(sung_lines.sung_models, "tagger_weights", return_value={}),
        mock.patch.object(sung_lines.sound_tagger, "tags", return_value=_STEPS) as tags,
    ):
        yield tags


def test_the_tags_are_made_during_isolation_and_prepare_uses_them(tags):
    """The tagger has run, on its own thread and with the request's context, before prepare is called."""
    utils.THREAD_CONTEXT.task_id = "task-7"
    seen, tagged = {}, threading.Event()

    def _tag(*_args):
        seen.update(thread=threading.current_thread().name, task=utils.THREAD_CONTEXT.task_id)
        tagged.set()
        return _STEPS

    tags.side_effect = _tag
    sung_lines.tag_early(MIX, _MODEL, _GPU, _not_paused)
    assert tagged.wait(5)
    prepared = sung_lines.prepare(MIX, STEM, None, _MODEL)
    assert seen == {"thread": "sound-tagger", "task": "task-7"}
    assert prepared.steps is _STEPS and prepared.regions == [{"start": 1.0, "end": 3.0}]
    tags.assert_called_once()


_CASES = {
    "isolation-on-the-cpu": ({"SUNG_LINES": "auto"}, SimpleNamespace(device_type="CPU"), _MODEL, None),
    "no-preprocessor": ({"SUNG_LINES": "auto"}, None, _MODEL, None),
    "engine-without-regions": ({"SUNG_LINES": "auto"}, _GPU, SimpleNamespace(engine_type="PARAKEET"), None),
    "recovery-off": ({"SUNG_LINES_RECOVER": 0.0}, _GPU, _MODEL, None),
    "always": ({"SUNG_LINES": "always"}, _GPU, _MODEL, None),
    "never": ({"SUNG_LINES": "never"}, _GPU, _MODEL, None),
    "selective-isolation": ({"SUNG_LINES": "auto"}, _GPU, _MODEL, 0.5),
    "turned-off": ({"SUNG_LINES_TAGGER_DURING_ISOLATION": False}, _GPU, _MODEL, None),
}


@pytest.mark.parametrize(("settings", "preprocessor", "model", "selective"), _CASES.values(), ids=_CASES)
def test_nothing_starts_early_where_today_s_order_is_kept(settings, preprocessor, model, selective):
    """The CPU's cores are isolation's own, selective isolation tags first itself, and the rest don't tag before the decode."""
    utils.THREAD_CONTEXT.selective_isolation = selective
    with mock.patch.multiple(config_sung, **settings), mock.patch.object(early_tagging, "start") as start:
        sung_lines.tag_early(MIX, model, preprocessor, _not_paused)
    start.assert_not_called()


def test_turned_off_the_tags_are_made_after_isolation_with_the_same_result(tags):
    """prepare makes them itself then, on the job's own thread, as before."""
    threads = []

    def _tag(*_args):
        threads.append(threading.current_thread())
        return _STEPS

    tags.side_effect = _tag
    with mock.patch.object(config_sung, "SUNG_LINES_TAGGER_DURING_ISOLATION", False):
        sung_lines.tag_early(MIX, _MODEL, _GPU, _not_paused)
        assert not threads
        prepared = sung_lines.prepare(MIX, STEM, None, _MODEL)
    assert threads == [threading.current_thread()]
    assert prepared.steps is _STEPS and prepared.regions == [{"start": 1.0, "end": 3.0}]


def test_a_pause_holds_the_tagger_and_is_answered_on_the_job_s_thread(tags):
    """While a priority request waits, the tagger stands still; the job's own check, called while it waits here, lets it go."""
    pending, resumed, on_thread = threading.Event(), threading.Event(), []
    pending.set()

    def _tag(_audio, _weights, pause, _step):
        pause()
        resumed.set()
        return _STEPS

    def _check():
        on_thread.append(threading.current_thread())
        pending.clear()

    tags.side_effect = _tag
    sung_lines.tag_early(MIX, _MODEL, _GPU, pending.is_set)
    assert not resumed.wait(0.3)
    assert sung_lines.prepare(MIX, STEM, _check, _MODEL).steps is _STEPS
    assert on_thread[0] is threading.current_thread()


def test_a_failure_is_reported_by_prepare_and_the_tags_are_made_after_the_decode(tags, caplog):
    """The warning prepare always logged, and apply tags again, as without the early start."""
    tags.side_effect = [RuntimeError("tagger broke"), _STEPS]
    sung_lines.tag_early(MIX, _MODEL, _GPU, _not_paused)
    with caplog.at_level(logging.WARNING):
        prepared = sung_lines.prepare(MIX, STEM, None, _MODEL)
    assert prepared.steps is None and "Sung lines not recovered: RuntimeError: tagger broke" in caplog.text
    out = sung_lines.apply([{"start": 1.0, "end": 3.0, "text": "La la"}], MIX, STEM, None, prepared)
    assert out[0]["sung"] and tags.call_count == 2


def _endless(stopped):
    """A tagger that works until its pause check ends it."""

    def _tag(_audio, _weights, pause, _step):
        try:
            while True:
                pause()
        finally:
            stopped.set()

    return _tag


def test_isolation_that_hands_the_mix_back_stops_the_tagger(tags):
    """Isolation skipped or failed: the decode doesn't wait for tags nothing will use."""
    stopped = threading.Event()
    tags.side_effect = _endless(stopped)
    sung_lines.tag_early(MIX, _MODEL, _GPU, _not_paused)
    prepared = sung_lines.prepare(MIX, MIX, None, _MODEL)
    assert prepared.steps is None and not prepared.regions
    assert stopped.wait(5)


def test_a_request_that_fails_in_isolation_leaves_no_tagger_running(tags):
    """run_transcription raises; the tagger it started ends."""
    stopped = threading.Event()
    tags.side_effect = _endless(stopped)
    lock = mock.MagicMock()
    lock.__enter__.return_value = (_MODEL, "CUDA:0")
    lock.__exit__.return_value = False
    with (
        mock.patch.object(model_manager, "model_lock_ctx", return_value=lock),
        mock.patch.object(model_manager, "will_isolate_vocals", return_value=True),
        mock.patch.object(model_manager, "_resolve_preprocessor_for_unit", return_value=_GPU),
        mock.patch.object(model_manager, "isolate_vocals", side_effect=RuntimeError("worker failed")),
        pytest.raises(RuntimeError, match="worker failed"),
    ):
        model_manager.run_transcription(MIX, "en", "transcribe")
    assert stopped.wait(5)


def test_a_check_that_raises_while_waiting_stops_the_tagger(tags):
    """The job's thread leaves; so does the tagger."""
    stopped = threading.Event()
    tags.side_effect = _endless(stopped)
    sung_lines.tag_early(MIX, _MODEL, _GPU, _not_paused)
    sung_lines.prepare(MIX, STEM, mock.Mock(side_effect=RuntimeError("gone")), _MODEL)
    assert stopped.wait(5)


def test_tags_for_another_file_are_not_taken(tags):
    """Only the audio the job was started for."""
    sung_lines.tag_early(MIX, _MODEL, _GPU, _not_paused)
    assert early_tagging.take("/tmp/other.wav") is None
    assert early_tagging.take(MIX) is not None and early_tagging.take(MIX) is None


def test_a_second_start_replaces_the_first(tags):
    """The first tagger ends rather than running on out of reach."""
    stopped = threading.Event()
    tags.side_effect = _endless(stopped)
    sung_lines.tag_early(MIX, _MODEL, _GPU, _not_paused)
    early_tagging.start(MIX, lambda _pause: _STEPS, _not_paused)
    assert stopped.wait(5)
    assert early_tagging.take(MIX).result(None) is _STEPS
