"""A pause keeps every line of the piece the worker has decoded, and the priority task waits no longer for it.

INTEL-WHISPER hands over the lines of a five-minute chunk at once. Bazarr asked for a language meanwhile,
one line was kept, and the rest of the chunk was decoded again after each such question.
"""

import threading
import time

import pytest

from modules.inference import scheduler
from modules.inference.engines import isolated_engine, worker_channel, worker_runtime
from modules.inference.runtime import resumable_decode
from tests.inference.engines import worker_fixtures

FILM = [f"line {i}" for i in range(12)]
CALL = {"language": "en", "vad_filter": True}


@pytest.fixture(name="film")
def fixture_film(monkeypatch, tmp_path):
    """The whole film's file, and slices of it that say where they begin. Returns ``(path, the slices' starts)``."""
    starts = []

    def extract(_path, start, _duration):
        starts.append(start)
        target = tmp_path / f"slice-{len(starts)}.wav"
        target.write_text(str(start), encoding="utf-8")
        return str(target)

    monkeypatch.setattr(resumable_decode.resume_tail.vad, "extract_slice_to_file", extract)
    whole = tmp_path / "film.wav"
    whole.write_text("0", encoding="utf-8")
    return str(whole), starts


@pytest.fixture(name="engine_of")
def fixture_engine_of(monkeypatch):
    """Builds an isolated engine on a real worker with a :class:`worker_fixtures.PieceEngine`."""
    channel = worker_channel.WorkerChannel(worker_fixtures.piece_worker_main, name="piece-worker", log_tag="Piece", call_timeout_sec=30.0)
    monkeypatch.setitem(isolated_engine._CHANNELS, "INTEL-WHISPER", channel)
    yield lambda model_id: isolated_engine.IsolatedEngine("INTEL-WHISPER", model_id, {"id": "test:0", "type": "GPU", "name": "Test"})
    channel.shutdown()


class Questions:
    """A priority task that asks at the given calls of ``pending`` (all of them with None), and how long it then waited."""

    def __init__(self, at=None):
        self.at = at
        self.calls = 0
        self.asked = None
        self.waits = []

    def pending(self):
        """Whether the task is asking now; it goes on asking until it gets the unit."""
        self.calls += 1
        if self.asked is None and (self.at is None or self.calls in self.at):
            self.asked = time.monotonic()
        return self.asked is not None

    def answered(self):
        """The unit is free: the wait ends."""
        if self.asked is not None:
            self.waits.append(time.monotonic() - self.asked)
        self.asked = None


def _decoded(model, path, questions):
    consume = {"task": "transcribe", "pause_pending": questions.pending, "preemption_check": questions.answered}
    results, _ = resumable_decode.decode(model, path, dict(CALL), None, consume=consume)
    return [(seg["start"], seg["end"], seg["text"]) for seg in results]


@pytest.mark.parametrize(("held", "resumed_at"), [(0, [4.0, 8.0]), (1, [3.0, 6.0, 9.0])])
def test_a_film_with_pauses_comes_out_as_one_without(engine_of, film, held, resumed_at):
    """A question is waiting all the time: each pass still gets through its piece, no line is lost and none comes twice."""
    path, starts = film
    model = engine_of(f"12:4:{held}:2")
    without = _decoded(model, path, Questions(at=()))
    questions = Questions()
    assert _decoded(model, path, questions) == without
    assert [text for _, _, text in without] == FILM
    assert starts == resumed_at
    assert len(questions.waits) == len(resumed_at) + 1


def test_the_question_does_not_wait_for_the_next_piece(engine_of, film, caplog):
    """The worker stops before it, so the unit is free as soon as the lines are read. The log says that it stopped by itself."""
    caplog.set_level("INFO")
    questions = Questions(at=(1,))
    assert [text for _, _, text in _decoded(engine_of("12:4:0:15"), film[0], questions)] == FILM
    assert len(questions.waits) == 1
    assert questions.waits[0] < 1.0
    assert caplog.text.count("Asked to pause, the worker stopped by itself") == 1 and "didn't stop" not in caplog.text


def test_a_question_after_the_next_piece_has_begun_waits_for_it_once(engine_of, film, monkeypatch, caplog):
    """The worker has all lines out before the word reaches it: it finishes the piece it is in, and no line comes twice.

    The log says that it was cancelled.
    """
    caplog.set_level("INFO")
    monkeypatch.setattr(resumable_decode, "READY_LINES_SEC", 0.2)
    questions = Questions(at=(4,))
    model = engine_of("12:4:0:10")
    tell = model.pause_before_next_piece
    monkeypatch.setattr(isolated_engine.IsolatedEngine, "pause_before_next_piece", lambda _self: time.sleep(0.3) or tell())
    assert [text for _, _, text in _decoded(model, film[0], questions)] == FILM
    assert film[1] == [4.0]
    assert questions.waits[0] < 2.0
    assert "Asked to pause, the worker didn't stop by itself in time" in caplog.text


def test_another_film_on_the_same_worker_does_not_hide_a_pause(engine_of, film, monkeypatch, tmp_path):
    """Two Intel units share one worker. The second film's stream begins between the end of the first one's and the look at why it ended."""
    first = engine_of("12:4:0:2")
    second = isolated_engine.IsolatedEngine("INTEL-WHISPER", "6:3:0:0", {"id": "test:1", "type": "NPU", "name": "Test 2"})
    other = tmp_path / "other.wav"
    other.write_text("0", encoding="utf-8")
    real, lines = isolated_engine.IsolatedEngine.stopped_early, []

    def after_the_other_film(self):
        if not lines:
            thread = threading.Thread(target=lambda: lines.extend(_decoded(second, str(other), Questions(at=()))))
            thread.start()
            thread.join(30)
        return real(self)

    monkeypatch.setattr(isolated_engine.IsolatedEngine, "stopped_early", after_the_other_film)
    assert [text for _, _, text in _decoded(first, film[0], Questions(at=(1,)))] == FILM
    assert len(lines) == 6


def test_a_question_in_the_last_piece_waits_without_a_slice_on_the_disk(engine_of, film, tmp_path):
    """The cut-out rest of the film can be large, and the temp folder can be in memory."""
    slices = []
    questions = Questions()
    waited = questions.answered
    questions.answered = lambda: slices.append(sorted(path.name for path in tmp_path.glob("slice-*"))) or waited()
    assert [text for _, _, text in _decoded(engine_of("12:4:0:1"), film[0], questions)] == FILM
    assert slices == [[], [], []]


def test_a_stop_takes_no_more_lines(engine_of, film, monkeypatch):
    """The client has left: the stream is closed at the first line, and the job ends."""
    told = []
    monkeypatch.setattr(isolated_engine.IsolatedEngine, "pause_before_next_piece", told.append)
    monkeypatch.setattr(scheduler.abandoned, "pending", lambda: True)
    with pytest.raises(scheduler.abandoned.JobAbandoned):
        _decoded(engine_of("12:4:0:2"), film[0], Questions())
    assert not told


def test_a_client_that_leaves_after_the_question_is_no_pause_that_failed(engine_of, film, monkeypatch, caplog):
    """The worker was asked to pause, then the client left: it's cancelled for that, and the log doesn't say it was too slow."""
    caplog.set_level("INFO")
    tell, asked = isolated_engine.IsolatedEngine.pause_before_next_piece, []
    monkeypatch.setattr(isolated_engine.IsolatedEngine, "pause_before_next_piece", lambda self: asked.append(self) or tell(self))
    monkeypatch.setattr(scheduler.abandoned, "pending", lambda: bool(asked))
    with pytest.raises(scheduler.abandoned.JobAbandoned):
        _decoded(engine_of("12:4:0:2"), film[0], Questions())
    assert asked and "Asked to pause" not in caplog.text


def test_an_old_pause_does_not_stop_the_next_stream(engine_of, film):
    """The word reached the worker in the last piece, or after it: the next film runs through."""
    path, starts = film
    model = engine_of("3:3:0:1")
    assert len(_decoded(model, path, Questions(at=(1,)))) == 3
    model.pause_before_next_piece()
    model = engine_of("12:4:0:1")
    assert [text for _, _, text in _decoded(model, path, Questions(at=()))] == FILM
    assert not starts


def test_a_worker_that_hangs_holds_the_question_up_for_a_moment_only(monkeypatch):
    """What is left of READY_LINES_SEC is how long the next line may take; then the stream is closed as before."""

    class Model:
        """An isolated engine whose next line never comes."""

        IS_ISOLATED_ENGINE = True
        waited: list = []

        def pause_before_next_piece(self):
            """It has pieces."""
            return True

        def next_segment_is_ready(self, wait_sec):
            """After the whole wait, no."""
            self.waited.append(wait_sec)
            return False

    monkeypatch.setattr(resumable_decode.time, "monotonic", lambda: 5.0)
    assert resumable_decode._pause_once_read(Model(), lambda: True, [])()
    assert Model.waited == [resumable_decode.READY_LINES_SEC]
    assert resumable_decode._pause_once_read(Model(), lambda: True, [5.0 - resumable_decode.READY_LINES_SEC])()
    assert len(Model.waited) == 1


def test_an_engine_that_hands_over_line_by_line_pauses_as_before():
    """Only INTEL-WHISPER has pieces: any other engine is asked nothing and paused at once."""
    engine = object.__new__(isolated_engine.IsolatedEngine)  # without its worker, which would load a model
    engine.engine_type = "FASTER-WHISPER"
    asked_at = []
    assert resumable_decode._pause_once_read(engine, lambda: True, asked_at)()
    assert not asked_at


def test_outside_a_stream_a_piece_begins_without_a_question():
    """The engine also runs in the server's own process, where no parent can ask."""
    assert worker_runtime.before_next_piece(1) is None


def test_a_pipe_that_ended_counts_as_ready(monkeypatch):
    """So the stream reports the worker's death, rather than a pause hiding it."""

    class Broken:
        """A connection whose other side is gone."""

        def poll(self, _wait):
            """As a closed pipe answers."""
            raise OSError

    channel = worker_channel.WorkerChannel(worker_fixtures.piece_worker_main, name="t", log_tag="T")
    assert channel.next_is_ready(0) is False
    monkeypatch.setitem(channel._state, "conn", Broken())
    assert channel.next_is_ready(0) is True
