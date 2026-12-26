"""A card that hangs during vocal isolation costs its own job, not the ones after it. With a real worker process."""

import time

import pytest

from modules.inference.engines import worker_channel
from modules.inference.pipeline.preprocessing import isolated
from modules.inference.stopping import JobAbandoned
from tests.inference.engines import prep_worker_fixtures

UNIT = {"id": "cuda:0", "type": "CUDA", "name": "NVIDIA GPU 0"}


@pytest.fixture(name="channel")
def fixture_channel(monkeypatch):
    """A worker that may go 1.5 s without getting further, and that is given up 1 s after a cancel."""
    channel = worker_channel.WorkerChannel(
        prep_worker_fixtures.worker_main, name="stuck-uvr-worker", log_tag="Stuck UVR", call_timeout_sec=30.0
    )
    monkeypatch.setitem(getattr(isolated, "_CHANNELS"), "CUDA", channel)
    monkeypatch.setattr(isolated, "_CALL_TIMEOUT_SEC", 1.5)
    monkeypatch.setattr(worker_channel, "_ABANDON_DRAIN_TIMEOUT_SEC", 1.0)
    yield channel
    channel.shutdown()


def test_a_separation_that_hangs_is_ended_and_the_next_film_gets_through(channel):
    """The ticks went on for as long as the worker's thread lived, so the limit never came. There's no second try."""
    prep, pid = isolated.IsolatedPreprocessor(UNIT), channel.call("pid")
    prep.preprocess_audio("/tmp/one.wav")
    assert prep.separator is not None
    channel.call("hang_next")
    began = time.monotonic()
    with pytest.raises(worker_channel.WorkerTimeoutError):
        prep.preprocess_audio("/tmp/two.wav")
    assert time.monotonic() - began < 10
    assert prep.separator is None  # or the next offload would start a worker to release nothing
    assert prep.preprocess_audio("/tmp/three.wav") == "/tmp/three.wav.vocals.wav"
    assert channel.call("pid") != pid


def _drop_a_film(prep):
    def _gone():
        raise JobAbandoned

    with pytest.raises(JobAbandoned):
        prep.preprocess_audio("/tmp/one.wav", yield_cb=_gone)


def test_a_film_behind_a_dropped_one_that_hangs_gets_a_new_worker(channel, monkeypatch):
    """The first film's client went away, and the worker lives on with the thread that hangs. The second film is isolated."""
    monkeypatch.setattr(worker_channel, "_ABANDON_DRAIN_TIMEOUT_SEC", 40.0)  # the worker waits 30 s for its thread
    prep, pid = isolated.IsolatedPreprocessor(UNIT), channel.call("pid")
    channel.call("hang_next")
    _drop_a_film(prep)
    assert channel.call("pid") == pid
    monkeypatch.setattr(worker_channel, "_ABANDON_DRAIN_TIMEOUT_SEC", 1.0)
    assert prep.preprocess_audio("/tmp/two.wav") == "/tmp/two.wav.vocals.wav"
    assert channel.call("pid") != pid


def test_the_wait_behind_a_slow_dropped_film_is_not_the_next_ones(channel, monkeypatch):
    """The dropped one's piece goes on for longer than the limit and gets on. The film behind it then has its own 1.5 s."""
    monkeypatch.setattr(worker_channel, "_ABANDON_DRAIN_TIMEOUT_SEC", 10.0)
    prep, pid = isolated.IsolatedPreprocessor(UNIT), channel.call("pid")
    channel.call("configure", chunks=10, delay=0.4)
    channel.call("one_long_piece", give_up_after=0.2)
    _drop_a_film(prep)
    channel.call("configure", chunks=1, delay=0.5)
    assert prep.preprocess_audio("/tmp/two.wav") == "/tmp/two.wav.vocals.wav"
    assert channel.call("pid") == pid


def test_a_worker_too_busy_to_load_is_replaced(channel, monkeypatch):
    """It still waits for a dropped film's thread. That says nothing about the next film, so it gets its second try."""
    call, answers = channel.call, [worker_channel.WorkerTimeoutError("no answer")]

    def _call(command, **kwargs):
        if command == "load" and answers:
            raise answers.pop()
        return call(command, **kwargs)

    monkeypatch.setattr(channel, "call", _call)
    assert isolated.IsolatedPreprocessor(UNIT).preprocess_audio("/tmp/two.wav") == "/tmp/two.wav.vocals.wav"
    assert not answers


@pytest.mark.parametrize("limit", [1.5, 0.0], ids=["slow", "no limit"])
def test_a_slow_separation_that_gets_on_is_left_alone(channel, monkeypatch, limit):
    """Longer than the limit in all, with a sign from each model call. ``0`` turns the limit off, also for one without signs."""
    monkeypatch.setattr(isolated, "_CALL_TIMEOUT_SEC", limit)
    channel.call("configure", chunks=6 if limit else 1, delay=0.5 if limit else 2.0)
    assert isolated.IsolatedPreprocessor(UNIT).preprocess_audio("/tmp/clip.wav") == "/tmp/clip.wav.vocals.wav"
