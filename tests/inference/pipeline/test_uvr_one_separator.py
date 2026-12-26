"""A film too long for the cache folder is separated by the unit's own separator, pointed at the job's folder meanwhile.

It got a separator of its own before, with a second model on the card, 2.3 GB on an RTX 5080.
A file's size stands for its length in seconds here, and for the room it needs.
"""

import errno
import os
import shutil
import tempfile
import threading
import types
from pathlib import Path
from unittest import mock

import pytest

from modules.core import config, utils
from modules.inference.pipeline import preprocessing
from modules.inference.pipeline.preprocessing import helpers, stems

PIECE = 10
SHORT, LONG = 5, 25  # LONG is three pieces, and doesn't fit in the cache


class _Cancelled(Exception):
    """What the worker's callback raises when the job is cancelled."""


def _no_room(path):
    """audio-separator's AudioExportError for a full folder: it has the file's path, and the OSError as its cause."""
    error = RuntimeError(f"Failed to publish audio output {path}")
    setattr(error, "path", str(path))
    error.__cause__ = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    return error


class _Separator:
    """audio-separator's use of its folder, the same in 0.48.0 and 0.49.1.

    The model gets a copy when it is loaded, and writes there. While a long file goes through in pieces, both point at a
    temporary folder and the piece length is off, and the finished vocals go to the separator's folder.
    """

    made: list = []
    full: tuple = ()  # the folders without room for the finished vocals

    def __init__(self, output_dir, chunk_duration, **_settings):
        self.output_dir, self.chunk_duration = output_dir, chunk_duration
        self.model_instance, self.pieces, self.limits, self.fails = None, [], [], False
        self.made.append(self)

    def load_model(self, _name):
        """Load the model, with its copy of the folder."""
        self.model_instance = types.SimpleNamespace(output_dir=self.output_dir)

    def separate(self, path):
        """Give the vocals' names: only the name for a short file, the whole path for a merged one."""
        return self._separate_file(path)

    def _separate_file(self, path, _names=None):
        length = os.path.getsize(path)
        if self.chunk_duration and length > self.chunk_duration:
            return self._in_pieces(path, length)
        if self.fails:
            raise RuntimeError("the card failed")
        self.pieces.append(length)
        self.limits.append(self.chunk_duration)
        name = f"{Path(path).stem}_(Vocals).wav"
        Path(self.model_instance.output_dir, name).write_bytes(b"x" * length)
        return [name]

    def _in_pieces(self, path, length):
        before = self.output_dir, self.model_instance.output_dir, self.chunk_duration
        folder = tempfile.mkdtemp()
        try:
            for start in range(0, length, self.chunk_duration):
                piece = Path(folder, f"{Path(path).stem}_{start}.wav")
                piece.write_bytes(b"x" * min(before[2], length - start))
                self.output_dir = self.model_instance.output_dir = folder
                self.chunk_duration = None
                try:
                    self._separate_file(str(piece))
                finally:
                    self.output_dir, self.model_instance.output_dir, self.chunk_duration = before
            merged = Path(self.output_dir, f"{Path(path).stem}_(Vocals).wav")
            if self.output_dir in self.full:
                raise _no_room(merged)
            merged.write_bytes(b"x" * length)
            return [str(merged)]
        finally:
            shutil.rmtree(folder)


@pytest.fixture(name="folders")
def _folders(tmp_path, monkeypatch):
    """The cache, and the disk folder for what is too long for it."""
    cache, disk, system = tmp_path / "cache", tmp_path / "disk", tmp_path / "system"
    cache.mkdir()
    system.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system))
    monkeypatch.setattr(_Separator, "made", [])
    monkeypatch.setattr(preprocessing, "Separator", _Separator)
    monkeypatch.setattr(preprocessing, "CACHE_DIR", cache)
    monkeypatch.setattr(helpers, "CACHE_DIR", cache)
    monkeypatch.setattr(config, "PERSISTENT_TEMP_DIR", str(disk))
    monkeypatch.setattr(config, "UVR_CHUNK_DURATION", PIECE)
    monkeypatch.setattr(config, "resolve_temp_dir", lambda first, other, _free, size: other if size >= LONG else os.path.abspath(first))
    monkeypatch.setattr(utils, "prepare_for_uvr", lambda path, **_options: path)
    monkeypatch.setattr(utils, "get_audio_duration", os.path.getsize)
    onnxruntime = mock.MagicMock(__version__="1", **{"get_available_providers.return_value": ["CPUExecutionProvider"]})
    monkeypatch.setattr(preprocessing, "ort", onnxruntime)
    return types.SimpleNamespace(cache=cache, disk=disk, system=system)


@pytest.fixture(name="film")
def _film(tmp_path):
    return _file(tmp_path / "film.wav", LONG)


def _file(path, length):
    path.write_bytes(b"x" * length)
    return str(path)


def _manager(kind="CPU"):
    return preprocessing.PreprocessingManager({"id": kind, "type": kind, "name": kind})


def _assert_as_made(manager, folders):
    """The unit has its one separator, as the next job expects it."""
    (separator,) = _Separator.made
    assert manager.separator is separator
    _assert_put_back(separator, folders)


def _assert_put_back(separator, folders):
    """It writes to the cache again, in pieces of the normal length."""
    assert (separator.output_dir, separator.model_instance.output_dir) == (str(folders.cache), str(folders.cache))
    assert separator.chunk_duration == PIECE


def test_a_long_film_and_the_short_file_after_it_use_one_separator(folders, film, tmp_path):
    """The film's vocals are in the disk folder and tracked, so they go with the request, and the short file's are in the cache."""
    manager, tracked = _manager(), []
    token = utils.REQUEST_TRACKED_FILES_VAR.set(tracked)
    try:
        assert manager.preprocess_audio(film, force=True) == str(folders.disk / "film_(Vocals).wav")
        assert tracked == [str(folders.disk / "film_(Vocals).wav")]
        _assert_as_made(manager, folders)
        assert manager.preprocess_audio(_file(tmp_path / "short.wav", SHORT), force=True) == str(folders.cache / "short_(Vocals).wav")
    finally:
        utils.REQUEST_TRACKED_FILES_VAR.reset(token)
    assert os.listdir(folders.cache) == ["short_(Vocals).wav"]
    _assert_as_made(manager, folders)


@pytest.mark.parametrize("ending", ["failed", "cancelled"])
def test_a_long_film_that_ends_early_leaves_the_separator_as_it_was(folders, film, tmp_path, ending):
    """Both end in the middle of the pieces, where audio-separator has its own folder set."""
    manager = _manager()

    def after_the_first_piece():
        if _Separator.made and _Separator.made[0].pieces:
            if ending == "cancelled":
                raise _Cancelled
            _Separator.made[0].fails = True

    if ending == "cancelled":
        with pytest.raises(_Cancelled):
            manager.preprocess_audio(film, force=True, yield_cb=after_the_first_piece)
    else:
        assert manager.preprocess_audio(film, force=True, yield_cb=after_the_first_piece) == film
    assert _Separator.made[0].pieces == [PIECE]
    _assert_as_made(manager, folders)
    _Separator.made[0].fails = False
    assert manager.preprocess_audio(_file(tmp_path / "short.wav", SHORT), force=True) == str(folders.cache / "short_(Vocals).wav")


def test_a_job_that_runs_while_the_film_waits_gets_the_separator_as_it_was(folders, film, tmp_path):
    """In the server's own process a pause lets another job use the unit's separator between two of the film's pieces.

    That job's vocals went to the film's folder for the pieces, which goes with the film, and a long one went through
    whole instead of in pieces.
    """
    manager, other, seen = _manager("CUDA"), _file(tmp_path / "other.wav", 2 * PIECE), {}

    def other_job():
        _assert_as_made(manager, folders)
        seen["path"] = manager.preprocess_audio(other, force=True)

    def pause():
        if "path" not in seen and _Separator.made and _Separator.made[0].pieces:
            thread = threading.Thread(target=other_job)
            thread.start()
            thread.join(timeout=20)

    assert manager.preprocess_audio(film, force=True, yield_cb=pause) == str(folders.disk / "film_(Vocals).wav")
    assert seen["path"] == str(folders.cache / "other_(Vocals).wav")
    assert os.path.getsize(seen["path"]) == 2 * PIECE
    assert _Separator.made[0].pieces == [PIECE, PIECE, PIECE, PIECE, LONG % PIECE]
    assert _Separator.made[0].limits == [None] * 5, "a piece would be cut again"
    assert os.listdir(folders.cache) == ["other_(Vocals).wav"], "a piece of the film went to the cache after a pause"
    _assert_as_made(manager, folders)


def test_a_film_that_is_cancelled_while_another_job_waits_leaves_that_job_alone(folders, film, tmp_path):
    """Both are between two pieces, on one separator. The film ends there, and the other job goes on with its own folder."""
    manager, other, seen = _manager("CUDA"), _file(tmp_path / "other.wav", 2 * PIECE), {}
    other_waits, film_is_gone = threading.Event(), threading.Event()

    def other_pauses():
        if len(_Separator.made[0].pieces) == 2 and not other_waits.is_set():
            other_waits.set()
            seen["in time"] = film_is_gone.wait(timeout=20)

    def other_job():
        seen["path"] = manager.preprocess_audio(other, force=True, yield_cb=other_pauses)

    thread = threading.Thread(target=other_job)

    def cancelled_later():
        if _Separator.made and _Separator.made[0].pieces:
            thread.start()
            assert other_waits.wait(timeout=20)
            raise _Cancelled

    with pytest.raises(_Cancelled):
        manager.preprocess_audio(film, force=True, yield_cb=cancelled_later)
    film_is_gone.set()
    thread.join(timeout=20)
    assert seen == {"in time": True, "path": str(folders.cache / "other_(Vocals).wav")}
    assert os.path.getsize(seen["path"]) == 2 * PIECE
    assert os.listdir(folders.cache) == ["other_(Vocals).wav"]
    _assert_as_made(manager, folders)


def test_a_film_goes_on_when_its_separator_is_unloaded_in_a_pause(folders, film, tmp_path):
    """The film keeps the one it has, and the next job gets a new one, which nothing of the film's reaches."""
    manager = _manager()

    def unload():
        if _Separator.made and _Separator.made[0].pieces and manager.separator is _Separator.made[0]:
            manager.offload()

    assert manager.preprocess_audio(film, force=True, yield_cb=unload) == str(folders.disk / "film_(Vocals).wav")
    assert manager.separator is None
    assert manager.preprocess_audio(_file(tmp_path / "short.wav", SHORT), force=True) == str(folders.cache / "short_(Vocals).wav")
    first, second = _Separator.made
    assert (first.pieces, second.pieces) == ([PIECE, PIECE, LONG % PIECE], [SHORT])
    _assert_put_back(first, folders)
    _assert_put_back(second, folders)


def test_a_full_cache_sends_the_same_separator_to_the_disk(folders, tmp_path, monkeypatch, caplog):
    """By its size there was room for the film, but the finished vocals didn't fit any more: once more, with the vocals on disk."""
    monkeypatch.setattr(_Separator, "full", (str(folders.cache),))
    manager, film = _manager(), _file(tmp_path / "film.wav", 2 * PIECE)
    assert manager.preprocess_audio(film, force=True) == str(folders.disk / "film_(Vocals).wav")
    assert f"No space left on {folders.cache} " in caplog.text
    assert _Separator.made[0].pieces == [PIECE] * 4
    assert not os.listdir(folders.cache)
    _assert_as_made(manager, folders)


def test_with_every_folder_full_the_job_goes_on_and_the_separator_is_put_back(folders, film, tmp_path, monkeypatch):
    """The film runs unseparated, and the short file after it is separated as always."""
    monkeypatch.setattr(_Separator, "full", (str(folders.disk), str(folders.system)))
    manager = _manager()
    assert manager.preprocess_audio(film, force=True) == film
    assert stems.take_isolation_skip().startswith("the disk is full")
    _assert_as_made(manager, folders)
    assert manager.preprocess_audio(_file(tmp_path / "short.wav", SHORT), force=True) == str(folders.cache / "short_(Vocals).wav")


def test_the_cpu_goes_on_with_a_long_film_that_failed_on_the_card(folders, film, tmp_path):
    """The CPU's separator goes to the disk and back the same way. Neither is kept, and the next job gets a new one on the card."""
    manager = _manager("CUDA")

    def the_card_fails_after_the_first_piece():
        if _Separator.made and _Separator.made[0].pieces:
            _Separator.made[0].fails = True

    voice = manager.preprocess_audio(film, force=True, yield_cb=the_card_fails_after_the_first_piece)
    assert voice == str(folders.disk / "film_(Vocals).wav")
    card, cpu = _Separator.made
    assert (card.pieces, cpu.pieces) == ([PIECE], [PIECE, PIECE, LONG % PIECE])
    _assert_put_back(card, folders)
    _assert_put_back(cpu, folders)
    assert manager.separator is None
    assert manager.preprocess_audio(_file(tmp_path / "short.wav", SHORT), force=True) == str(folders.cache / "short_(Vocals).wav")
    assert manager.separator is _Separator.made[2]
