"""On a processor the isolation worker goes before a film is decoded: both held about 3 GB, and 6 GB weren't enough. With a real worker."""

import os
import signal
import threading
import time
from types import SimpleNamespace

import pytest

from modules.core import utils
from modules.inference.engines import worker_channel
from modules.inference.pipeline import vad
from modules.inference.pipeline.preprocessing import isolated
from modules.inference.runtime import model_manager, resumable_decode
from tests.inference.engines import prep_worker_fixtures

UNIT = {"id": "CPU", "type": "CPU", "name": "Host CPU"}
ON_CPU, ON_A_CARD = SimpleNamespace(device="cpu"), SimpleNamespace(device="cuda")


@pytest.fixture(name="channel")
def fixture_channel(monkeypatch):
    """The processor's isolation worker."""
    channel = worker_channel.WorkerChannel(prep_worker_fixtures.worker_main, name="room-uvr", log_tag="Room UVR", call_timeout_sec=30.0)
    monkeypatch.setitem(getattr(isolated, "_CHANNELS"), "CPU", channel)
    yield channel
    channel.shutdown()


@pytest.fixture(name="prep")
def fixture_prep(channel):
    """A processor's preprocessor that has isolated once, so its worker is there with its model."""
    prep = isolated.IsolatedPreprocessor(UNIT)
    prep.preprocess_audio("/tmp/question.wav")
    assert channel.is_running() and prep.separator is not None
    return prep


class _Decoder:
    """Two passes: a question stops the first one. It notes whether the isolation worker is there as each one begins."""

    device = "cpu"

    def __init__(self, channel):
        self.channel, self.seen = channel, []

    def transcribe(self, _path, **_call):
        """One line each time."""
        self.seen.append(self.channel.is_running())
        at = 2.0 * len(self.seen)
        line = SimpleNamespace(start=at - 2.0, end=at, text="a line", words=None)
        return iter([line, line]), SimpleNamespace(language="en", language_probability=0.9, duration=4.0)


def test_the_worker_is_gone_when_a_film_begins_and_when_it_goes_on_after_a_question(channel, prep, monkeypatch):
    """The question isolates 30 seconds of sound in a new worker, and that one goes as well."""
    monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", "FASTER-WHISPER")
    decoder, asked, isolations = _Decoder(channel), iter([True]), []

    def _question():
        isolations.append(prep.preprocess_audio("/tmp/question.wav"))
        assert channel.is_running()

    consume = {"task": "transcribe", "pause_pending": lambda: next(asked, False), "preemption_check": _question}
    clips = [{"start": 0.0, "end": 2.0}, {"start": 2.0, "end": 4.0}]
    resumable_decode.decode(decoder, "film.wav", {"language": "en"}, clips, consume=consume)
    assert isolations == ["/tmp/question.wav.vocals.wav"]
    assert decoder.seen == [False, False]


def test_the_worker_is_gone_before_the_rest_of_the_film_is_read(channel, prep, monkeypatch):
    """After a question the server reads and scans the rest first. That takes memory as well, more for a longer film."""
    monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", "FASTER-WHISPER")
    asked, there = iter([True]), []

    def _scan(*_, **__):
        there.append(channel.is_running())
        return [{"start": 2.0, "end": 4.0}]

    monkeypatch.setattr(vad, "get_speech_timestamps_from_path", _scan)
    question = {"pause_pending": lambda: next(asked, False), "preemption_check": lambda: prep.preprocess_audio("/tmp/question.wav")}
    resumable_decode.decode(
        _Decoder(channel), "film.wav", {"language": "en", "vad_filter": True}, None, consume={"task": "transcribe", **question}
    )
    assert there == [False]


@pytest.mark.usefixtures("prep")
def test_the_worker_is_gone_once_the_films_own_isolation_is_through(channel, monkeypatch):
    """The film's language, its speech and its songs are looked for next, before the decode."""
    prep = isolated.IsolatedPreprocessor(UNIT)
    monkeypatch.setattr(utils.THREAD_CONTEXT, "clean_audio", True, raising=False)
    monkeypatch.setattr(model_manager, "isolate_vocals", lambda path, *_: prep.preprocess_audio(path))
    monkeypatch.setattr(model_manager, "check_preemption", lambda: None)
    vocals = getattr(model_manager, "_isolate_vocals_if_needed")("/tmp/film.wav", "CPU", {}, ON_CPU)
    assert vocals == "/tmp/film.wav.vocals.wav" and not channel.is_running()


def test_nothing_starts_a_worker_only_to_free_it(channel, prep):
    """The offload after a job and the unload of an idle server ask no worker that has ended."""
    isolated.make_room_for(ON_CPU)
    prep.offload()
    assert prep.separator is None
    prep.unload_model()
    assert not channel.is_running()


def test_the_next_isolation_gets_a_new_worker(channel, prep):
    """It costs that worker's start, and nothing else."""
    first = channel.call("pid")
    isolated.make_room_for(ON_CPU)
    assert prep.preprocess_audio("/tmp/next.wav") == "/tmp/next.wav.vocals.wav"
    assert channel.call("pid") != first


def test_a_worker_that_isolates_is_left_alone(channel, prep):
    """The decode doesn't wait for it either."""
    first, isolating = channel.call("pid"), threading.Event()
    channel.call("configure", chunks=8, delay=0.25)
    done = []
    film = threading.Thread(target=lambda: done.append(prep.preprocess_audio("/tmp/film.wav", yield_cb=isolating.set)))
    film.start()
    assert isolating.wait(20)
    began = time.monotonic()
    isolated.make_room_for(ON_CPU)
    assert time.monotonic() - began < 0.5
    film.join(20)
    assert done == ["/tmp/film.wav.vocals.wav"]
    assert channel.call("pid") == first


@pytest.mark.usefixtures("prep")
def test_a_film_keeps_its_worker_for_all_its_pieces(channel, monkeypatch):
    """Another film's decode asks between two of them, when the worker is free. Two films cost each other one start, not one a piece."""
    prep, pids = isolated.IsolatedPreprocessor(UNIT), []

    def _pieces(audio_path, *_):
        for _ in range(3):
            prep.preprocess_audio(audio_path)
            pids.append(channel.call("pid"))
            isolated.make_room_for(ON_CPU)
        return audio_path

    monkeypatch.setattr(utils.THREAD_CONTEXT, "clean_audio", True, raising=False)
    monkeypatch.setattr(model_manager, "isolate_vocals", _pieces)
    monkeypatch.setattr(model_manager, "check_preemption", lambda: None)
    getattr(model_manager, "_isolate_vocals_if_needed")("/tmp/film.wav", "CPU", {})
    assert len(pids) == 3 and len(set(pids)) == 1
    isolated.make_room_for(ON_CPU)  # its isolation is through
    assert not channel.is_running()


def test_a_film_that_fails_to_isolate_holds_no_worker(channel):
    """Else the worker would stay for good."""
    with pytest.raises(RuntimeError), isolated.film_isolates():
        raise RuntimeError("no voice")
    channel.call("pid")
    isolated.make_room_for(ON_CPU)
    assert not channel.is_running()


@pytest.mark.usefixtures("prep")
def test_a_decode_on_a_card_leaves_it(channel):
    """There the two don't share the memory that ran out."""
    isolated.make_room_for(ON_A_CARD)
    assert channel.is_running()


def test_a_cards_worker_stays(channel, monkeypatch):
    """It holds the card's memory, and starting it takes longer."""
    monkeypatch.delitem(getattr(isolated, "_CHANNELS"), "CPU")
    monkeypatch.setitem(getattr(isolated, "_CHANNELS"), "CUDA", channel)
    channel.call("pid")
    isolated.make_room_for(ON_CPU)
    assert channel.is_running()


def _killed(channel, how=signal.SIGKILL):
    """The system ends the idle worker."""
    os.kill(channel.call("pid"), how)
    deadline = time.monotonic() + 10
    while channel.is_running() and time.monotonic() < deadline:
        time.sleep(0.05)


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def test_a_worker_killed_while_idle_leaves_a_line_when_it_is_found(channel, caplog):
    """Linux ends a big process when the memory runs out. An idle worker has no job to tell of it, so the next decode does."""
    _killed(channel)
    isolated.make_room_for(ON_CPU)
    assert len(_warnings(caplog)) == 1 and "give the container more memory." in _warnings(caplog)[0]
    isolated.make_room_for(ON_CPU)
    channel.call("pid")
    assert len(_warnings(caplog)) == 1


def test_only_the_isolation_worker_names_the_settings_that_switch_it_off(monkeypatch, caplog):
    """A language question starts it too, with the isolation of films off. A decode worker isn't helped by either."""
    monkeypatch.setattr(isolated.preprocessing_worker, "worker_main", prep_worker_fixtures.worker_main)
    monkeypatch.delitem(getattr(isolated, "_CHANNELS"), "CPU", raising=False)
    channel = isolated.channel_for("CPU")
    try:
        _killed(channel)
        isolated.make_room_for(ON_CPU)
    finally:
        channel.shutdown()
        monkeypatch.delitem(getattr(isolated, "_CHANNELS"), "CPU", raising=False)
    assert "ENABLE_VOCAL_SEPARATION" in _warnings(caplog)[0] and "ENABLE_LD_PREPROCESSING" in _warnings(caplog)[0]


@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGSEGV])
def test_another_signal_says_nothing_of_memory(channel, caplog, how):
    """A crash in a library has other causes."""
    _killed(channel, how)
    isolated.make_room_for(ON_CPU)
    assert not channel.is_running() and not _warnings(caplog)


def test_a_worker_the_server_ends_leaves_none(channel, caplog):
    """Only an end from outside is one to tell of."""
    channel.call("pid")
    channel.end_if_free()
    channel.end_if_free()
    channel.call("pid")
    assert not _warnings(caplog)


class _Stubborn:
    """A process that hangs in a library and doesn't hear the server's first signal, only the kill."""

    exitcode = None

    def is_alive(self):
        """Until it's killed."""
        return self.exitcode is None

    def terminate(self):
        """Not heard."""

    def join(self, timeout=None):
        """Nothing to wait for."""

    def kill(self):
        """This one works."""
        self.exitcode = -9


def test_a_worker_the_server_has_to_kill_leaves_none(channel, caplog):
    """It ends by the same signal as one that the system kills."""
    process = _Stubborn()
    getattr(channel, "_state")["process"] = process
    channel.end_if_free()
    assert process.exitcode == -9 and not channel.is_running() and not _warnings(caplog)
