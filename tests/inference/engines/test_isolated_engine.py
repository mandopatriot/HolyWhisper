"""End-to-end tests for the out-of-process engine proxy.

These run a real subprocess executing ``inference_worker``'s real streaming handlers.
Only ``engine_factory.create_engine`` is stubbed, so the transport, the segment/info
normalisation and the proxy's iterator contract are all genuinely exercised without
loading multi-gigabyte weights.
"""

import contextlib
import os
import resource
import signal

import pytest

from modules.inference.engines import isolated_engine, worker_channel, worker_runtime
from modules.inference.engines.base import InferenceInfo, SegmentWrapper
from modules.inference.runtime import init_failures, model_manager
from tests.inference.engines import worker_fixtures

UNIT = {"id": "test:0", "type": "GPU", "name": "Test Accelerator"}


@pytest.fixture(name="engine")
def _engine(monkeypatch):
    channel = worker_channel.WorkerChannel(
        worker_fixtures.engine_worker_main,
        name="test-engine-worker",
        log_tag="TestEngine",
        call_timeout_sec=30.0,
        lock_warn_sec=30.0,
    )
    monkeypatch.setitem(isolated_engine._CHANNELS, "INTEL-WHISPER", channel)
    try:
        yield isolated_engine.IsolatedEngine("INTEL-WHISPER", "3", UNIT)
    finally:
        channel.shutdown()


def test_transcribe_returns_info_before_segments(engine):
    segments, info = engine.transcribe("/tmp/audio.wav")

    assert isinstance(info, InferenceInfo)
    assert info.language == "es"
    assert info.language_probability == pytest.approx(0.87)
    assert info.duration == pytest.approx(12.5)


def test_transcribe_streams_typed_segments(engine):
    segments, _info = engine.transcribe("/tmp/audio.wav")
    collected = list(segments)

    assert len(collected) == 3
    assert all(isinstance(segment, SegmentWrapper) for segment in collected)
    assert [s.text for s in collected] == ["segment 0", "segment 1", "segment 2"]
    assert collected[1].start == pytest.approx(1.0)


def test_segments_arrive_incrementally_rather_than_as_one_batch(engine):
    """The parent must be able to act on a segment before the worker has finished.

    This is what keeps per-segment progress and cooperative preemption meaningful.
    """
    segments, _info = engine.transcribe("/tmp/audio.wav")

    first = next(segments)
    assert first.text == "segment 0"

    segments.close()


def test_abandoning_transcription_preserves_the_worker(engine):
    """Preemption abandons the segment iterator; that must not cost a model reload."""
    segments, _info = engine.transcribe("/tmp/audio.wav")
    next(segments)
    segments.close()

    assert engine._channel.call("loaded_handles") == ["test:0"], "model should still be resident"

    segments, _info = engine.transcribe("/tmp/audio.wav")
    assert len(list(segments)) == 3


def test_isolation_env_is_applied_inside_the_worker(engine):
    """Intel workers must start with CUDA blanked, so no CUDA context can ever form."""
    assert engine._channel.call("isolation_env_seen", handle=engine.handle, name="CUDA_VISIBLE_DEVICES") == ""


def test_isolation_follows_the_unit_vendor_not_the_engine(engine):
    """The overrides follow the hardware a worker serves: an Intel unit gets the GPU row whatever engine runs on it."""
    seen = {
        name: engine._channel.call("isolation_env_seen", handle=engine.handle, name=name) for name in worker_runtime.ISOLATION_ENV["GPU"]
    }
    assert seen == worker_runtime.ISOLATION_ENV["GPU"]


def test_a_cuda_unit_keeps_its_own_gpu():
    assert "CUDA_VISIBLE_DEVICES" not in worker_runtime.ISOLATION_ENV.get("CUDA", {})


def test_detect_language_rejects_decoded_samples(engine):
    """Sending arrays would copy audio across the pipe; paths only."""
    with pytest.raises(TypeError, match="audio path"):
        engine.detect_language([0.0, 0.1, 0.2])


def test_unload_releases_the_model_but_keeps_the_process(engine):
    engine.unload()
    assert engine._channel.call("loaded_handles") == []
    assert engine._channel.is_running(), "other units' models must survive one unit unloading"


def test_worker_crash_is_survived_by_reloading_the_model(engine):
    """A dead worker becomes a slow request, not a failed one."""
    list(engine.transcribe("/tmp/audio.wav")[0])
    engine._channel.shutdown()

    segments, info = engine.transcribe("/tmp/audio.wav")
    assert info.language == "es"
    assert len(list(segments)) == 3


@contextlib.contextmanager
def _no_free_file_handle():
    """The process can't open anything more, so it can't start another one either."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (3, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_a_unit_whose_worker_was_killed_and_cant_start_again_leaves_the_pool(engine, monkeypatch):
    """The kernel ended the worker, and the machine has no room for a new one. The unit was free again at once and took each job."""
    monkeypatch.setattr(model_manager, "MODEL_POOL", {UNIT["id"]: engine})
    monkeypatch.setattr(init_failures, "LAST_INIT_ERROR", {})
    worker = engine._channel._state["process"]
    os.kill(worker.pid, signal.SIGKILL)
    worker.join(10)
    assert worker.exitcode == -signal.SIGKILL

    with _no_free_file_handle():
        model_manager.bring_back(UNIT)
    assert model_manager.MODEL_POOL == {}
    assert "OSError: [Errno 24]" in init_failures.LAST_INIT_ERROR[UNIT["id"]]

    engine.load_again_if_ended()  # with room again, the same engine works
    assert len(list(engine.transcribe("/tmp/audio.wav")[0])) == 3
