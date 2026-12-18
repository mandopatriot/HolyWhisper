"""UVR progress from the isolated preprocessing worker reaches the request's task.

The worker process has no scheduler entry for the request's task, so its progress updates
used to be dropped with a "Missing task registry entry ... current_position" warning on every
chunk, and the dashboard showed no separation progress. The worker now relays them as
``progress`` events, and the parent applies them on the request's thread.
"""

from __future__ import annotations

import types

import pytest

from modules.core import utils
from modules.inference import scheduler
from modules.inference.pipeline import preprocessing_worker
from modules.inference.pipeline.preprocessing import helpers, isolated

from .test_isolated_preprocessor_unit import FakeChannel, _preprocessor


class _ChunkedManager:
    """Reports chunk progress through the real helpers, as a chunked separation does."""

    def preprocess_audio(self, audio_path, force=False, yield_cb=None, stage="Vocal Separation"):
        """Report the first of two chunks done, then return a stem path."""
        del force, yield_cb
        helpers.progress_target().update_task_progress(5, stage)
        sep = types.SimpleNamespace()
        helpers._reset_chunk_tracking_state(sep)
        utils.THREAD_CONTEXT.uvr_chunk_paths_len = 2
        utils.THREAD_CONTEXT.uvr_audio_dur = 100.0
        utils.THREAD_CONTEXT.uvr_chunk_duration = 50
        helpers._update_chunk_progress(sep, start_phase=False)
        return audio_path + ".vocals.wav"


@pytest.fixture(name="registered")
def _registered():
    """Register the chunked manager under a handle for the test, then remove it."""
    preprocessing_worker._MANAGERS["progress"] = _ChunkedManager()
    yield "progress"
    preprocessing_worker._MANAGERS.pop("progress", None)


def test_the_relay_coalesces_updates_and_empties_on_take():
    """Only the newest progress travels, metadata fields merge, and a second take is empty."""
    relay = preprocessing_worker.ProgressRelay()
    assert relay.take() is None
    relay.update_task_progress(10, "a")
    relay.update_task_metadata(current_position=1.0)
    relay.update_task_progress(20, "b")
    relay.update_task_metadata(current_position=2.0)
    assert relay.take() == {"event": "progress", "progress": 20, "stage": "b", "metadata": {"current_position": 2.0}}
    assert relay.take() is None


def test_in_process_separation_still_reports_to_the_scheduler():
    """Without the worker's relay on the thread, progress goes to the scheduler as before."""
    assert helpers.progress_target() is scheduler


def test_the_worker_stream_carries_chunk_progress_before_the_result(registered, monkeypatch):
    """The chunk progress the separation reports reaches the parent, not the worker's own scheduler."""
    missing = []
    monkeypatch.setattr(scheduler, "update_task_metadata", lambda **kw: missing.append(kw))
    monkeypatch.setattr(scheduler, "update_task_progress", lambda *a, **kw: missing.append(a))
    events = list(preprocessing_worker._separate(registered, "/tmp/clip.wav"))
    assert not missing
    progress = [e for e in events if e["event"] == "progress"]
    assert len(progress) == 1
    assert progress[0]["metadata"] == {"current_position": 50.0}
    assert progress[0]["stage"].startswith("Vocal Separation (1/2 segments")
    assert isinstance(progress[0]["progress"], int)
    assert events[-1] == {"event": "result", "path": "/tmp/clip.wav.vocals.wav"}
    assert events.index(progress[0]) < len(events) - 1


def test_the_parent_applies_relayed_progress_to_the_request_task(monkeypatch):
    """A progress event updates the request's task on the request's thread, then the stream goes on."""
    applied = []
    monkeypatch.setattr(isolated.scheduler, "update_task_metadata", lambda **kw: applied.append(("meta", kw)))
    monkeypatch.setattr(isolated.scheduler, "update_task_progress", lambda p, s=None: applied.append(("progress", p, s)))
    channel = FakeChannel(
        stream_events=[
            {"event": "progress", "progress": 30, "stage": "Vocal Separation (1/2)", "metadata": {"current_position": 50.0}},
            {"event": "tick"},
            {"event": "result", "path": "/tmp/clip.vocals.wav"},
        ]
    )
    yields = []
    result = _preprocessor(channel).preprocess_audio("/tmp/clip.wav", yield_cb=lambda: yields.append(1))
    assert result == "/tmp/clip.vocals.wav"
    assert applied == [("meta", {"current_position": 50.0}), ("progress", 30, "Vocal Separation (1/2)")]
    assert len(yields) == 2


def test_a_metadata_only_event_leaves_progress_alone(monkeypatch):
    """An event without a progress value updates only the metadata it carries."""
    applied = []
    monkeypatch.setattr(isolated.scheduler, "update_task_metadata", lambda **kw: applied.append(("meta", kw)))
    monkeypatch.setattr(isolated.scheduler, "update_task_progress", lambda *a: applied.append(("progress", a)))
    isolated.apply_worker_progress({"event": "progress", "metadata": {"current_position": 5.0}})
    assert applied == [("meta", {"current_position": 5.0})]


def test_a_tick_applies_nothing(monkeypatch):
    """A plain heartbeat leaves the task alone."""
    applied = []
    monkeypatch.setattr(isolated.scheduler, "update_task_metadata", lambda **kw: applied.append(kw))
    monkeypatch.setattr(isolated.scheduler, "update_task_progress", lambda *a: applied.append(a))
    isolated.apply_worker_progress({"event": "tick"})
    assert not applied
