"""A film too long for the cache folder gets a second separator, and its model runs the server's own MDX loop too.

It ran audio-separator's loop before, half as fast on an RTX 5080. A file's size stands for the room it needs.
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

    def __init__(self, ran):
        self.ran = ran

    def initialize_model_settings(self):
        """The library sets the window's size here."""

    def run_model(self, batch):
        """The model itself."""
        return batch

    def demix(self, _mix, is_match_mix=False):
        """The library's loop."""
        self.ran.append("the library's second pass" if is_match_mix else "the library's loop")


class _Separator:
    """audio-separator's Separator: every new one builds its model anew, and a separation asks for both passes."""

    made: list = []

    def __init__(self, output_dir, **_settings):
        self.output_dir, self.chunk_duration, self.model_instance, self.ran = output_dir, None, None, []
        self.made.append(self)

    def load_model(self, _name):
        """Build the model."""
        self.model_instance = _Mdx(self.ran)

    def separate(self, path):
        """Separate the file. The preprocessing wraps the inner step."""
        return self._separate_file(path)

    def _separate_file(self, path, _names=None):
        self.model_instance.demix("mix")
        self.model_instance.demix("mix", is_match_mix=True)
        stem = Path(self.output_dir, f"{Path(path).stem}_(Vocals).wav")
        stem.write_bytes(b"x")
        return [str(stem)]


@pytest.fixture(name="film")
def _film(tmp_path, monkeypatch):
    """Isolate a film of a size, and give back the separators that were made."""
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
    monkeypatch.setattr(mdx_batching, "batched_demix", lambda model, _mix, _windows: model.ran.append("the server's loop"))
    real = shutil.disk_usage
    usage = types.SimpleNamespace(total=ROOM, used=0, free=ROOM)
    monkeypatch.setattr(mount_helpers.shutil, "disk_usage", lambda path: usage if Path(path) == cache else real(path))

    def isolate(size):
        audio = tmp_path / "film.wav"
        audio.write_bytes(b"x" * size)
        manager = preprocessing.PreprocessingManager({"id": "CPU", "type": "CPU", "name": "CPU"})
        voice = manager.preprocess_audio(str(audio), force=True)
        assert Path(voice).parent == (cache if len(_Separator.made) == 1 else disk)
        return _Separator.made

    return isolate


def test_a_short_film_uses_the_units_own_separator(film):
    """It has room in the cache folder: one separator, with the server's loop."""
    (own,) = film(SHORT)
    assert own.ran == ["the server's loop"]


def test_a_long_films_own_separator_runs_the_servers_loop_too(film):
    """The second separator's model is a new one, so it needs the loop as well, and no second pass."""
    own, second = film(LONG)
    assert not own.ran
    assert second.ran == ["the server's loop"]
