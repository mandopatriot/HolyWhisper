"""audio-separator as far as its pieces go: it cuts a file, isolates each piece and joins the voices. It needs no model.

A piece is ``PIECE`` bytes of the file and stands for ``config.UVR_CHUNK_DURATION`` seconds. Folders, names and the order of the steps are
the library's (0.48.0).
"""

import hashlib
import os
import shutil
import signal
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace

from modules.core import config, utils
from tests.inference.pipeline import failing_separator

PIECE = 100
#: For the worker process: the folder where it writes which pieces it makes, and what happens at which making, such as "2 asks 4 dies".
FOLDER, HAPPENS = "TEST_PIECES_FOLDER", "TEST_PIECES_HAPPENS"


class Separator:
    """The library's class. ``on_piece`` gets the number of the piece and the provider before the piece is made."""

    model_instance = None
    onnx_execution_provider = ()
    on_piece = staticmethod(lambda number, provider: None)
    on_join = staticmethod(lambda: None)

    def __init__(self, output_dir, chunk_duration=None, mdx_params=None, **_settings):
        self.output_dir, self.chunk_duration = output_dir, chunk_duration
        self.arch_specific_params = {"MDX": mdx_params}

    def load_model(self, name):
        """The model's name is all there is of it, and the folder for its voices, as the library's models have one."""
        self.model = name
        self.model_instance = SimpleNamespace(output_dir=self.output_dir)

    def separate(self, path, names=None):
        """The library's own entry."""
        return self._separate_file(path, names)

    def _separate_file(self, path, names=None):
        if self.chunk_duration is not None and os.path.getsize(path) > PIECE:
            return self._in_pieces(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem.startswith("chunk_"):
            self.on_piece(int(stem.removeprefix("chunk_")) + 1, self.onnx_execution_provider[0].removesuffix("ExecutionProvider"))
        with open(path, "rb") as sound:
            voice = hashlib.sha256(sound.read() + repr((self.model, self.arch_specific_params)).encode()).digest()
        name = f"{stem}_(Vocals)_model.wav"
        with open(os.path.join(self.output_dir, name), "wb") as file:
            file.write(voice)
        return [name]

    def _in_pieces(self, path):
        folder = tempfile.mkdtemp(prefix="audio-separator-chunks-")
        try:
            sounds = self._cut(path, folder)
            settings = self.chunk_duration, self.output_dir
            voices = []
            for sound in sounds:
                self.chunk_duration, self.output_dir = None, folder
                try:
                    voices += self._separate_file(sound)
                finally:
                    self.chunk_duration, self.output_dir = settings
            self.on_join()
            joined = os.path.join(self.output_dir, f"{os.path.splitext(os.path.basename(path))[0]}_(Vocals).wav")
            with open(joined, "wb") as file:
                for voice in voices:
                    with open(os.path.join(folder, voice), "rb") as part:
                        file.write(part.read())
            return [joined]
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    @staticmethod
    def _cut(path, folder):
        sounds = []
        with open(path, "rb") as film:
            while piece := film.read(PIECE):
                sounds.append(os.path.join(folder, f"chunk_{len(sounds):04d}.wav"))
                with open(sounds[-1], "wb") as sound:
                    sound.write(piece)
        return sounds


def seconds(path):
    """How long the file would be."""
    return os.path.getsize(path) / PIECE * config.UVR_CHUNK_DURATION


def install(put=setattr, put_module=sys.modules.__setitem__, providers=("CPUExecutionProvider",)):
    """Put the stand-in into this process, for good or with monkeypatch's ``put`` and ``put_module``. Gives its class."""
    failing_separator.install(put, put_module, providers)
    library = ModuleType("audio_separator.separator")
    separator = type("Separator", (Separator,), {})
    setattr(library, "Separator", separator)
    put_module("audio_separator.separator", library)
    put(utils, "get_audio_duration", seconds)
    return separator


def made():
    """The pieces that the worker process has begun, in order."""
    with open(os.path.join(os.environ[FOLDER], "made"), encoding="utf-8") as file:
        return [int(line) for line in file]


def asked():
    """The file that is there while a question waits."""
    return os.path.join(os.environ[FOLDER], "asked")


def _in_the_worker(number, _provider):
    with open(os.path.join(os.environ[FOLDER], "made"), "a", encoding="utf-8") as file:
        file.write(f"{number}\n")
    words = os.environ[HAPPENS].split()
    happens = dict(zip(words[::2], words[1::2])).get(str(len(made())))
    if happens == "dies":
        os.kill(os.getpid(), signal.SIGKILL)
    if happens == "asks":
        with open(asked(), "wb"):
            pass
        time.sleep(1)  # the request hears of it within 0.2 s


def worker_main(conn):
    """The real worker process with the stand-in in it."""
    install().on_piece = staticmethod(_in_the_worker)
    failing_separator.REAL_WORKER_MAIN(conn)
