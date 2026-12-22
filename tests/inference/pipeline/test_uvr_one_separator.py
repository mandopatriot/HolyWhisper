"""A film too long for the cache folder is separated by the unit's own separator, pointed at the job's folder meanwhile.

It got a separator of its own before, with a second model on the card, 2.3 GB on an RTX 5080.
A file's size stands for its length in seconds here, and for the room it needs.
"""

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
from modules.inference.pipeline.preprocessing import helpers

PIECE = 10
SHORT, LONG = 5, 25  # LONG is three pieces, and doesn't fit in the cache


class _Cancelled(Exception):
    """What the worker's callback raises when the job is cancelled."""


class _Separator:
    """audio-separator 0.48.0's use of its folder.

    The model gets a copy when it is loaded, and writes there. While a long file goes through in pieces, both point at a
    temporary folder and the piece length is off, and the finished vocals go to the separator's folder.
    """

    made: list = []

    def __init__(self, output_dir, chunk_duration, **_settings):
        self.output_dir, self.chunk_duration = output_dir, chunk_duration
        self.model_instance, self.pieces, self.fails = None, [], False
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
            merged.write_bytes(b"x" * length)
            return [str(merged)]
        finally:
            shutil.rmtree(folder)


@pytest.fixture(name="folders")
def _folders(tmp_path, monkeypatch):
    """The cache, and the disk folder for what is too long for it."""
    cache, disk = tmp_path / "cache", tmp_path / "disk"
    cache.mkdir()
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
    return types.SimpleNamespace(cache=cache, disk=disk)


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
    assert os.listdir(folders.cache) == ["other_(Vocals).wav"], "a piece of the film went to the cache after a pause"
    _assert_as_made(manager, folders)
