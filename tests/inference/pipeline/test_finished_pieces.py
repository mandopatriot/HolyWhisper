"""A film goes on with its finished pieces after a pause or a failure (``UVR_KEEP_PIECES``).

Everything but the library is real here: the loop that starts the isolation again, the request's side, the worker's side and the manager
with its card and its way back to the processor. Only the last test has the worker in a process of its own, which it kills.
"""

import errno
import logging
import os
import sys
import tempfile
import threading
import time

import pytest

from modules.core import config, config_uvr, job_temp, utils
from modules.inference.engines import worker_channel
from modules.inference.pipeline import preprocessing, preprocessing_worker
from modules.inference.pipeline.preprocessing import finished_pieces, helpers, isolated
from modules.inference.runtime import resumable_decode
from tests.inference.pipeline import cutting_separator, failing_separator

CARD = {"id": "cuda:0", "type": "CUDA", "name": "Card"}
TASK = "aaaaaaaa-1111-4111-8111-111111111111"


class _Channel:
    """The worker without its process. A closed stream still cancels the separation and waits for its thread."""

    def __init__(self, film):
        self.lock = threading.Lock()
        self._film = film

    def call(self, command, **_request):
        """The manager is there already."""
        return {"loaded": True, "providers": []} if command == "state" else CARD["id"]

    def stream(self, _command, **request):
        """The worker's own generator."""
        self._film.requests.append(request)
        events = preprocessing_worker._separate(**{**request, "load": None})
        self._film.killed = False
        try:
            for event in events:
                if self._film.killed:
                    raise worker_channel.WorkerError("killed by signal 9")
                yield event
        finally:
            self._film.let_go.set()
            events.close()


class _Film:
    """A film in one job. ``happens`` has what happens while a piece is made, by the number of the making: the 1st, the 2nd and so on."""

    def __init__(self, folder, separator, pieces=5):
        self.path = str(folder / "film.wav")
        self.write(b"".join(bytes([65 + number]) * cutting_separator.PIECE for number in range(pieces))[:-30])
        self.made, self.requests, self.happens = [], [], {}
        self.asked, self.answered, self.killed = False, 0, False
        self.let_go = threading.Event()
        self.separator = separator
        separator.on_piece = staticmethod(self._on_piece)

    def write(self, sound):
        """The film's sound."""
        with open(self.path, "wb") as file:
            file.write(sound)

    def _on_piece(self, number, provider):
        self.made.append(number if provider == "CUDA" else f"{number} {provider}")
        self.happens.get(len(self.made), lambda: None)()

    def ask(self):
        """A question that interrupts the piece that is being made."""
        self.let_go.clear()
        self.asked = True
        self.wait_for_the_pause()

    def wait_for_the_pause(self):
        """The piece goes on until the film is interrupted for the question that waits."""
        assert self.let_go.wait(10)
        time.sleep(0.02)  # the stream sets its stop right after it

    def ask_in_vain(self):
        """A question that comes, and the piece goes on for a good while."""
        self.let_go.clear()
        self.asked = True
        assert not self.let_go.wait(0.2)

    def kill_the_worker(self):
        """Linux ends it. A film that was just interrupted doesn't hear of that any more."""
        self.let_go.wait(0.3)
        self.killed = True
        raise SystemExit  # ends the separation's thread without a word

    def answer(self):
        """The pause of the film, in which the question gets its answer."""
        self.asked = False
        self.answered += 1

    def isolate(self):
        """The job's isolation from its first start to its end. Gives the voice."""
        voice = resumable_decode.separate(
            isolated.IsolatedPreprocessor(CARD), self.path, force=True, stage="Vocal Separation", preemption_check=self.answer
        )
        with open(voice, "rb") as file:
            return file.read()


@pytest.fixture(name="film")
def _film(tmp_path, monkeypatch):
    monkeypatch.setattr(config_uvr, "UVR_KEEP_PIECES", True)
    monkeypatch.setattr(config, "PERSISTENT_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "UVR_MODEL_DIR", str(tmp_path))
    (tmp_path / config.VOCAL_SEPARATION_MODEL).write_bytes(b"model")
    monkeypatch.setattr(tempfile, "mkdtemp", tempfile.mkdtemp)  # restores the unpatched one
    monkeypatch.setattr(preprocessing_worker, "_HEARTBEAT_SEC", 0.01)
    monkeypatch.setattr(helpers, "_with_room", lambda folders, _path: folders)
    monkeypatch.setattr(preprocessing, "_candidate_output_dirs", lambda: [str(tmp_path / "voices"), str(tmp_path / "other disk")])
    separator = cutting_separator.install(
        monkeypatch.setattr,
        lambda name, module: monkeypatch.setitem(sys.modules, name, module),
        ("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    utils.THREAD_CONTEXT.reset()
    utils.THREAD_CONTEXT.task_id = TASK
    film = _Film(tmp_path, separator)
    monkeypatch.setattr(isolated, "channel_for", lambda _name: _Channel(film))
    monkeypatch.setattr(resumable_decode, "preemption_pending", lambda: film.asked)
    monkeypatch.setitem(preprocessing_worker._MANAGERS, CARD["id"], preprocessing.PreprocessingManager(CARD))
    yield film
    job_temp.remove_job_dir(config.PERSISTENT_DIR, TASK)
    utils.THREAD_CONTEXT.reset()


def _job_files():
    """What is in the job's folder, beside its own two files."""
    folder = job_temp.task_dir(config.PERSISTENT_DIR)
    return [name for name in os.listdir(folder) if name not in (job_temp.LOCK_NAME, job_temp.ANNOUNCED_NAME)]


@pytest.fixture(name="whole")
def _whole(film):
    """The voice of the same film when nobody interrupts it."""
    voice = film.isolate()
    assert film.made == [1, 2, 3, 4, 5]
    film.made.clear()
    return voice


def _log(caplog, words):
    return [record.getMessage() for record in caplog.records if words in record.getMessage()]


@pytest.mark.parametrize("piece", [1, 3, 5])
def test_a_question_costs_no_piece(film, whole, caplog, piece):
    """The piece that was running is put aside too, as the worker makes it to its end anyway."""
    caplog.set_level(logging.INFO)
    film.happens[piece] = film.ask
    assert film.isolate() == whole
    assert (film.made, film.answered) == ([1, 2, 3, 4, 5], 1)
    taken = ", ".join(f"chunk_{number:04d}" for number in range(piece))
    assert _log(caplog, "not isolated again") == [f"[UVR] Finished before and not isolated again: {taken}"]
    assert _log(caplog, "Resuming") == ["[UVR] Resuming Vocal Separation with its finished pieces"]
    assert not _log(caplog, "two units")
    assert not _job_files()


def test_a_question_while_the_voices_are_joined(film, whole):
    """Every piece is there, so the second start only joins them."""
    joins = iter([film.ask])
    film.separator.on_join = staticmethod(lambda: next(joins, lambda: None)())
    assert film.isolate() == whole
    assert (film.made, film.answered) == ([1, 2, 3, 4, 5], 1)


def test_questions_all_the_time(film, whole, caplog):
    """The first interruption is free. The next one waits until this start has put a new piece aside, and the log says so once.

    So each start gets further. The film is done while questions still come, and nothing is made twice.
    """
    caplog.set_level(logging.INFO)
    film.happens = {1: film.ask, 2: film.ask_in_vain, 3: film.wait_for_the_pause, 4: film.ask_in_vain, 5: film.wait_for_the_pause}
    assert film.isolate() == whole
    assert (film.made, film.answered) == ([1, 2, 3, 4, 5], 3)
    (told,) = _log(caplog, "A language detection waits for")
    assert told.endswith("won't be interrupted again before it has finished a new piece")


@pytest.mark.parametrize("pieces", [1, 5])
def test_without_a_piece_aside_it_starts_over_once(film, monkeypatch, caplog, pieces):
    """No hard links in the folder, or a film with one piece: as with the setting off."""
    if pieces == 1:
        film.write(b"A" * 70)
        film.separator.on_piece = staticmethod(lambda *_: None)
    refused = OSError(errno.EPERM, "Operation not permitted")
    monkeypatch.setattr(finished_pieces.os, "link", lambda *_: (_ for _ in ()).throw(refused))
    film.happens = {2: film.ask, 3: film.ask_in_vain}
    film.isolate()
    if pieces == 5:
        assert (film.made, film.answered) == ([1, 2, 1, 2, 3, 4, 5], 1)
        assert "Operation not permitted" in _log(caplog, "can't be kept")[0]
    assert not _job_files()


@pytest.mark.parametrize("place", [4, "the join"])
def test_a_film_that_kills_its_worker_at_the_same_place_ends_with_questions_too(film, place):
    """The last finished piece is made again after each kill. It isn't a new one, so the film isn't interrupted for it."""
    last = 5 if place == "the join" else 3

    def _on_piece(number, _provider):
        film.made.append(number)
        if number == place:
            film.kill_the_worker()
        if number == last:
            film.let_go.clear()
            film.asked = True

    answer = film.answer

    def _answer():
        answer()
        assert film.answered < 4, "it goes on for ever"

    film.answer = _answer
    film.separator.on_piece = staticmethod(_on_piece)
    film.separator.on_join = staticmethod(film.kill_the_worker if place == "the join" else lambda: None)
    with open(film.path, "rb") as file:
        assert film.isolate() == file.read()
    assert (film.answered, utils.THREAD_CONTEXT.isolation_skip_reason) == (1, None)
    assert not _job_files()


def test_the_speed_is_only_told_of_a_film_made_in_one_go(film, caplog):
    """The time is the last start's and the length the whole film's."""
    caplog.set_level(logging.INFO)
    film.isolate()
    film.happens[len(film.made) + 3] = film.ask
    film.isolate()
    film.isolate()
    told = [line.rpartition("Speed: ")[2] for line in _log(caplog, "Isolation complete")]
    assert len(told) == 3 and told[1] == "not known, 3 pieces were finished before)"
    assert [line.endswith("x)") for line in told] == [True, False, True]


def _card_error():
    raise failing_separator.ERRORS["onnxruntime"]()


def test_after_the_card_failed_the_last_finished_piece_is_made_again(film, whole, caplog):
    """The card may have been bad before it said so. The voice then comes from two units, and the log says it once."""
    caplog.set_level(logging.INFO)
    film.happens[4] = _card_error
    assert film.isolate() == whole
    assert film.made == [1, 2, 3, 4, "3 CPU", "4 CPU", "5 CPU"]
    assert _log(caplog, "two units") == ["[UVR] The pieces of this film's voice come from two units: 2 from CUDA and 3 from CPU"]


def test_a_pause_and_then_a_failure(film, whole):
    """The failed start made nothing, so the last finished piece is the one from before the pause."""
    film.happens = {2: film.ask, 3: _card_error}
    assert film.isolate() == whole
    assert film.made == [1, 2, 3, "2 CPU", "3 CPU", "4 CPU", "5 CPU"]


def test_a_failure_and_then_a_pause(film, whole):
    """A pause isn't a failure, and the one before it has been dealt with. After the pause the card gets another try."""
    film.happens = {3: _card_error, 6: film.ask}
    assert film.isolate() == whole
    assert film.made == [1, 2, 3, "2 CPU", "3 CPU", "4 CPU", 5]


@pytest.mark.parametrize(
    ("happens", "made", "mark"),
    [
        ({3: "fails", 5: "ask"}, [1, 2, 3, "2 CPU", "3 CPU", 4, 5], "cpu"),
        ({1: "fails", 2: "ask"}, [1, "1 CPU", 2, 3, 4, 5], "cpu"),  # its only one is put aside after the pause
        ({1: "fails", 2: "kill_the_worker"}, [1, "1 CPU", 1, 2, 3, 4, 5], None),  # lost with the worker
        ({1: "fails", 3: "kill_the_worker"}, [1, "1 CPU", "2 CPU", 1, 2, 3, 4, 5], None),  # made again after the kill
        ({2: "ask"}, [1, 2, 3, 4, 5], None),
    ],
)
def test_the_job_knows_when_a_part_of_the_voice_comes_from_the_processor(film, monkeypatch, happens, made, mark):
    """The start that finishes had its card. What it took from an earlier one counts too."""
    marks = {}
    monkeypatch.setattr(helpers.scheduler, "update_task_metadata", lambda **fields: marks.update(fields))
    film.happens = {number: _card_error if what == "fails" else getattr(film, what) for number, what in happens.items()}
    film.isolate()
    assert film.made == made
    reason = "the card failed before the isolation was interrupted" if mark else None
    assert (marks.get("isolation"), marks.get("isolation_cpu_reason")) == (mark, reason)


def _other_sound(film, _monkeypatch):
    with open(film.path, "r+b") as file:
        file.seek(cutting_separator.PIECE + 7)
        file.write(b"x")


def _settings(**changed):
    def _change(_film, monkeypatch):
        params = {**config_uvr.mdx_params(), **changed}
        monkeypatch.setattr(config_uvr, "mdx_params", lambda: params)
        preprocessing_worker._MANAGERS[CARD["id"]].separator = None

    return _change


def _other_model(_film, monkeypatch):
    monkeypatch.setattr(config, "VOCAL_SEPARATION_MODEL", "other.onnx")
    preprocessing_worker._MANAGERS[CARD["id"]].separator = None


def _same_model_changed(_film, _monkeypatch):
    with open(os.path.join(config.UVR_MODEL_DIR, config.VOCAL_SEPARATION_MODEL), "wb") as file:
        file.write(b"another model")


def _other_length(_film, monkeypatch):
    monkeypatch.setattr(config, "UVR_CHUNK_DURATION", 300)


def _kept(name):
    """The kept pieces' files of that name."""
    folder = os.path.join(job_temp.task_dir(config.PERSISTENT_DIR), finished_pieces.FOLDER)
    return [os.path.join(folder, piece, name) for piece in sorted(os.listdir(folder)) if "-" in piece]


def _without_the_sound(_film, _monkeypatch):
    for sound in _kept("sound"):
        os.remove(sound)


@pytest.mark.parametrize(
    ("change", "again"),
    [
        (_other_sound, [2]),
        (_settings(overlap=0.2), [1, 2, 3]),
        (_settings(batch_size=2), [1, 2, 3]),
        (_other_model, [1, 2, 3]),
        (_same_model_changed, [1, 2, 3]),
        (_other_length, [1, 2, 3]),
        (_without_the_sound, [1, 2, 3]),
    ],
)
def test_only_the_same_sound_with_the_same_model_and_settings_is_taken(film, monkeypatch, change, again):
    """Whatever changes between two starts, the voice is the one that a film gets that begins with the change."""
    film.happens[3] = film.ask
    answer = film.answer

    def _answer_and_change():
        answer()
        change(film, monkeypatch)

    film.answer = _answer_and_change
    voice = film.isolate()
    assert film.made == [1, 2, 3, *again, 4, 5]
    film.happens.clear()
    assert film.isolate() == voice


def test_a_piece_that_was_only_half_put_aside_is_made_again(film, whole):
    """As when the worker is killed between the sound and the voice."""
    film.happens[2] = film.ask
    answer = film.answer

    def _answer_after_a_kill():
        answer()
        os.rename(os.path.dirname(_kept("sound")[0]), os.path.join(os.path.dirname(os.path.dirname(_kept("sound")[0])), "unfinished"))

    film.answer = _answer_after_a_kill
    assert film.isolate() == whole
    assert film.made == [1, 2, 1, 3, 4, 5]


def _memory_error():
    raise failing_separator.ERRORS["memory"]()


def _full_disk():
    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


@pytest.mark.parametrize("ends", ["cancelled", "memory error", "full disk"])
@pytest.mark.parametrize("start", ["first", "second"])
def test_nothing_is_left_behind(film, tmp_path, start, ends):
    """In the job's folder and the voices' folder, however the isolation ends. After an error the film goes on with its own sound."""
    film.happens = {3: {"cancelled": film.ask, "memory error": _memory_error, "full disk": _full_disk}[ends]}
    if start == "second":
        film.happens[1] = film.ask
        if ends == "cancelled":
            film.happens.update({2: film.ask_in_vain, 3: film.wait_for_the_pause})
    answer = film.answer

    def _answer_or_cancel():
        answer()
        if ends == "cancelled" and len(film.made) == 3:
            raise InterruptedError

    film.answer = _answer_or_cancel
    if ends == "cancelled":
        with pytest.raises(InterruptedError):
            film.isolate()
    else:
        with open(film.path, "rb") as file:
            assert film.isolate() == file.read()
    assert not _job_files()
    assert not os.listdir(tmp_path / "voices")
    assert not finished_pieces.are_kept()


def test_the_disk_never_holds_a_sound_twice(film, whole):
    """The kept sounds are gone before the film is cut again. Hard links count once."""
    most = []

    def _measure(*_):
        folder = job_temp.task_dir(config.PERSISTENT_DIR)
        files = {os.stat(os.path.join(root, name)) for root, _, names in os.walk(folder) for name in names}
        most.append(sum(size for _inode, size in {(file.st_ino, file.st_size) for file in files}))

    film.separator.on_join = staticmethod(_measure)
    film.isolate()
    film.made.clear()
    film.happens = {2: film.ask}
    assert film.isolate() == whole
    assert most[1] == most[0]


class _WatchedLock:
    """The manager's lock. ``look`` runs each time just before it is let go."""

    def __init__(self, look):
        self._lock, self._look = threading.Lock(), look
        self.acquire = self._lock.acquire

    def release(self):
        """Let go of it."""
        try:
            self._look()
        finally:
            self._lock.release()

    def __enter__(self):
        self.acquire()

    def __exit__(self, *_):
        self.release()


@pytest.mark.parametrize("pause", ["none", "at a piece", "while the voices are joined"])
def test_everything_is_in_place_before_the_lock_is_let_go(film, whole, monkeypatch, pause):
    """Another start or another job can have the separator from then on: with the finished pieces, the mark, its own folder and length."""
    manager, seen = preprocessing_worker._MANAGERS[CARD["id"]], []

    def _look():
        separator, folder = manager.separator, os.path.dirname(utils.THREAD_CONTEXT.finished_pieces)
        if os.path.isdir(folder):  # not yet when the model has just been loaded
            folders = {separator.output_dir, separator.model_instance.output_dir}
            aside = len(_kept("voice")) == len(film.made)
            seen.append((aside, "no failure" in os.listdir(folder), folders, separator.chunk_duration))

    monkeypatch.setattr(manager, "_lock", _WatchedLock(_look))
    if pause == "at a piece":
        film.happens[2] = film.ask
    if pause == "while the voices are joined":
        joins = iter([film.ask])
        film.separator.on_join = staticmethod(lambda: next(joins, lambda: None)())
    assert film.isolate() == whole
    assert film.made == [1, 2, 3, 4, 5]
    assert len(seen) >= 11  # before and after each piece, and at the end
    assert all(state == (True, True, {str(helpers.CACHE_DIR)}, config.UVR_CHUNK_DURATION) for state in seen)


def test_a_full_folder_for_the_voice_costs_only_the_last_piece(film, whole, tmp_path):
    """The same separator goes on to the next folder, with the pieces that it has."""

    def _full():
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(tmp_path / "voices" / "film.wav"))

    joins = iter([_full])
    film.separator.on_join = staticmethod(lambda: next(joins, lambda: None)())
    assert film.isolate() == whole
    assert film.made == [1, 2, 3, 4, 5, 5]
    assert not _job_files()


def test_with_the_setting_off_nothing_is_kept(film, monkeypatch):
    """The worker isn't told of it, no link is made and no checksum, and the film starts over once as before."""
    monkeypatch.setattr(config_uvr, "UVR_KEEP_PIECES", False)
    for name in ("_Pieces", "_checksum", "_names"):
        monkeypatch.setattr(finished_pieces, name, None)
    film.happens = {2: film.ask, 3: film.ask_in_vain}
    film.isolate()
    assert film.made == [1, 2, 1, 2, 3, 4, 5]
    assert not any("pieces" in request for request in film.requests)


@pytest.mark.parametrize(
    ("happens", "made"),
    [
        ("4 dies", [1, 2, 3, 4, 3, 4, 5]),
        ("2 asks 4 dies", [1, 2, 3, 4, 3, 4, 5]),
        ("1 asks 3 asks 5 asks", [1, 2, 3, 4, 5]),
    ],
)
def test_a_worker_process(film, whole, tmp_path, monkeypatch, happens, made):
    """Killed, it can't clean up, the new worker does that. Only the last finished piece and the running one are made again."""
    monkeypatch.setenv(cutting_separator.FOLDER, str(tmp_path))
    monkeypatch.setenv(cutting_separator.HAPPENS, happens)
    channel = worker_channel.WorkerChannel(cutting_separator.worker_main, name="uvr-test-worker", log_tag="test", call_timeout_sec=60)
    monkeypatch.setattr(isolated, "channel_for", lambda _name: channel)
    monkeypatch.setattr(resumable_decode, "preemption_pending", lambda: os.path.exists(cutting_separator.asked()))
    film.answer = lambda: os.remove(cutting_separator.asked())
    try:
        assert film.isolate() == whole
    finally:
        channel.shutdown()
    assert cutting_separator.made() == made
    assert not _job_files()
