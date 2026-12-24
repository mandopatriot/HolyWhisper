"""A film goes on with its finished pieces after a pause or a failure (``UVR_KEEP_PIECES``).

Everything but the library and the process border is real here: the loop that starts the isolation again, the request's side, the worker's
side and the manager with its card and its way back to the processor.
"""

import errno
import logging
import os
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from modules.core import config, config_uvr, job_temp, utils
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
        try:
            for event in events:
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
        self.asked, self.answered = False, 0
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
        assert self.let_go.wait(10)
        time.sleep(0.02)  # the stream sets its stop right after it

    def ask_in_vain(self):
        """A question that comes, and the piece goes on for a good while."""
        self.let_go.clear()
        self.asked = True
        assert not self.let_go.wait(0.2)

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
    for provider in ("CUDAExecutionProvider", "CPUExecutionProvider"):
        assert provider  # both, so that the card's failure has a way back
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


def test_first(film):
    voice = film.isolate()
    assert film.made == [1, 2, 3, 4, 5]
    assert len(voice) == 5 * 32
    assert _job_files() == []
