"""A film too long for the cache folder runs the server's own MDX loop, like every other one.

It had a separator of its own once, whose model ran audio-separator's loop, half as fast on an RTX 5080. A file's
size stands for the room it needs.
"""

import shutil
import types
from pathlib import Path

import pytest

from modules.core import config, mount_helpers, utils
from modules.inference.pipeline import mdx_batching, preprocessing
from modules.inference.pipeline.preprocessing import helpers

ROOM = 1500  # free in the cache folder. A film needs one and a half times its size there
SHORT, LONG = 999, 1001


class _Mdx:
    """audio-separator's MDX model, as far as the server looks at it."""

    invert_using_spec = False

    def __init__(self, ran, output_dir):
        self.ran, self.output_dir = ran, output_dir

    def initialize_model_settings(self):
        """The library sets the window's size here."""

    def run_model(self, batch):
        """The model itself."""
        return batch

    def demix(self, _mix, is_match_mix=False):
        """The library's loop."""
        self.ran.append("the library's second pass" if is_match_mix else "the library's loop")


class _Separator:
    """audio-separator's Separator: every new one builds its model anew. The model writes to its own folder, in two passes."""

    made: list = []

    def __init__(self, output_dir, **_settings):
        self.output_dir, self.chunk_duration, self.model_instance, self.ran = output_dir, None, None, []
        self.made.append(self)

    def load_model(self, _name):
        """Build the model."""
        self.model_instance = _Mdx(self.ran, self.output_dir)

    def separate(self, path):
        """Separate the file. The preprocessing wraps the inner step."""
        return self._separate_file(path)

    def _separate_file(self, path, _names=None):
        self.model_instance.demix("mix")
        self.model_instance.demix("mix", is_match_mix=True)
        stem = Path(self.model_instance.output_dir, f"{Path(path).stem}_(Vocals).wav")
        stem.write_bytes(b"x")
        return [str(stem)]


@pytest.fixture(name="film")
def _film(tmp_path, monkeypatch):
    """Isolate a film of a size, and give back the one separator that was made and the voice's folder."""
    cache, disk = tmp_path / "cache", tmp_path / "disk"
    cache.mkdir()
    disk.mkdir()
    monkeypatch.setattr(_Separator, "made", [])
    monkeypatch.setattr(preprocessing, "Separator", _Separator)
    monkeypatch.setattr(preprocessing, "CACHE_DIR", cache)
    monkeypatch.setattr(helpers, "CACHE_DIR", cache)
    monkeypatch.setattr(config, "PERSISTENT_TEMP_DIR", str(disk))
    monkeypatch.setattr(config, "TEMP_DIR_MIN_FREE_BYTES", 1)
    monkeypatch.setattr(utils, "prepare_for_uvr", lambda path, **_options: path)
    monkeypatch.setattr(utils, "get_audio_duration", lambda _path: 1.0)
    ort = types.SimpleNamespace(
        InferenceSession=type("InferenceSession", (), {}), get_available_providers=lambda: ["CPUExecutionProvider"], __version__="1"
    )
    monkeypatch.setattr(preprocessing, "ort", ort)
    monkeypatch.setattr(mdx_batching, "batched_demix", lambda model, _mix, _windows, **_threads: model.ran.append("the server's loop"))
    real = shutil.disk_usage
    usage = types.SimpleNamespace(total=ROOM, used=0, free=ROOM)
    monkeypatch.setattr(mount_helpers.shutil, "disk_usage", lambda path: usage if Path(path) == cache else real(path))

    def isolate(size):
        audio = tmp_path / "film.wav"
        audio.write_bytes(b"x" * size)
        manager = preprocessing.PreprocessingManager({"id": "CPU", "type": "CPU", "name": "CPU"})
        voice = manager.preprocess_audio(str(audio), force=True)
        (separator,) = _Separator.made
        return separator, Path(voice).parent.name

    return isolate


@pytest.mark.parametrize(("size", "folder"), [(SHORT, "cache"), (LONG, "disk")], ids=["short", "long"])
def test_every_film_runs_the_servers_loop_on_the_units_own_separator(film, size, folder):
    """One separator however long the film is, the server's loop, and no second pass that nobody reads."""
    separator, voice_in = film(size)
    assert separator.ran == ["the server's loop"]
    assert voice_in == folder
