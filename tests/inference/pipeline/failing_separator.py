"""A separator whose model load or separation raises, for the server's own process and for its worker process."""

import contextlib
import os
import shutil
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace

import numpy as np

from modules.core import config, config_uvr, utils
from modules.inference.pipeline import mdx_batching, preprocessing, preprocessing_worker


class Fail(Exception):
    """onnxruntime's error as installed (1.24.1 to 1.32): straight from Exception. The test image has no onnxruntime."""

    __module__ = "onnxruntime.capi.onnxruntime_pybind11_state"


ERRORS = {
    "onnxruntime": lambda: Fail("[ONNXRuntimeError] : 1 : FAIL : Failed to allocate memory for requested buffer of size 1"),
    "memory": lambda: MemoryError("Unable to allocate 1.18 GiB for an array"),
    "exit": lambda: getattr(os, "_exit")(3),
}
#: "<error> <step> <provider or any>", in the environment because the worker process gets it too. With "waits" for the
#: error the step waits instead, until its file in the folder WAITING is gone. The file is named by the process's id.
SETTING = "TEST_SEPARATION_FAILS"
WAITING = "TEST_SEPARATION_WAITING"
#: The providers onnxruntime has in the worker process, the unit's own first.
PROVIDERS = "TEST_SEPARATION_PROVIDERS"
#: How long the worker process waits for the thread of a dropped separation, in seconds.
GIVE_UP_AFTER = "TEST_SEPARATION_GIVE_UP_AFTER"
#: Set, the separation goes through the server's loop with the next window prepared ahead, as on a card. The step
#: "separation" is then a call of the model by the loop's other thread.
AHEAD = "TEST_SEPARATION_AHEAD"
#: The steps that ran in this process, each with its provider.
RAN = []


class _Model:
    """An MDX model as far as the server's loop goes. ``step`` runs once a file, in the first call by the loop's other thread."""

    chunk_size, trim, overlap = 64, 8, 0.25
    invert_using_spec = False
    model_path = "hq3.onnx"

    def __init__(self, output_dir, step):
        self.output_dir, self._step, self._waits_for_its_turn = output_dir, step, False

    def initialize_model_settings(self):
        """The loop calls it for every file. The sizes are there already."""
        self._waits_for_its_turn = True

    def demix(self, mix, is_match_mix=False):
        """The library's loop, which the server replaces."""
        raise AssertionError("the library's own loop ran")

    def run_model(self, mix):
        """The transform there, the model, the transform back."""
        return self.model_run(mix * 2) / 2

    def model_run(self, spectrum):
        """The card's part."""
        if self._waits_for_its_turn and threading.current_thread().name.startswith("uvr-ahead"):
            self._waits_for_its_turn = False
            self._step()
        return spectrum


class _Separator:
    """audio-separator's Separator, as far as the preprocessing uses it. It passes both errors on as they are."""

    model_instance = None
    chunk_duration = None
    onnx_execution_provider = ()

    def __init__(self, output_dir, **_settings):
        self.output_dir = output_dir

    def load_model(self, _name):
        """Build the onnxruntime session. The model has the folder for its voices, as the library's have."""
        self._run("load")
        self.model_instance = SimpleNamespace(output_dir=self.output_dir)
        if os.environ.get(AHEAD):
            self.model_instance = _Model(self.output_dir, lambda: self._run("separation"))

    def separate(self, path, _names=None):
        """Run the model on the file. The preprocessing wraps the inner step, where it asks for a pause or a cancel."""
        return self._separate_file(path)

    def _separate_file(self, _path, _names=None):
        if isinstance(self.model_instance, _Model):
            sound = np.ones((2, 300), dtype=np.float32)
            np.testing.assert_allclose(self.model_instance.demix(sound), sound, rtol=1e-6)
            assert not [thread.name for thread in threading.enumerate() if thread.name.startswith("uvr-ahead")]
        else:
            self._run("separation")
        stem = os.path.join(self.output_dir, "stem_(Vocals).wav")
        with open(stem, "wb") as handle:
            handle.write(b"RIFF")
        return [stem]

    def _run(self, step):
        provider = self.onnx_execution_provider[0].removesuffix("ExecutionProvider")
        RAN.append((step, provider))
        error, failing_step, failing_provider = os.environ.get(SETTING, "no no no").split()
        if step == failing_step and failing_provider in (provider, "any"):
            if error == "waits":
                _wait()
            else:
                raise ERRORS[error]()


def _wait():
    file = os.path.join(os.environ[WAITING], str(os.getpid()))
    with open(file, "wb"):
        pass
    while os.path.exists(file):
        time.sleep(0.02)


def install(put=setattr, put_module=sys.modules.__setitem__, providers=("CPUExecutionProvider",)):
    """Put the stand-ins into this process: for good, or with monkeypatch's ``put`` and ``put_module``."""
    RAN.clear()
    library = ModuleType("audio_separator.separator")
    setattr(library, "Separator", type("Separator", (_Separator,), {}))  # a new class, as the preprocessing patches it
    put_module("audio_separator", ModuleType("audio_separator"))
    put_module("audio_separator.separator", library)
    session = type("InferenceSession", (), {})
    ort = SimpleNamespace(InferenceSession=session, get_available_providers=lambda: list(providers), __version__="1")
    put(preprocessing, "ort", ort)
    put(preprocessing, "Separator", None)
    put(utils, "prepare_for_uvr", lambda path, **_kwargs: path)
    if os.environ.get(AHEAD):
        put(config_uvr, "UVR_PREPARE_AHEAD", True)
        put(mdx_batching, "_on_a_card", lambda _model: True)
        put(mdx_batching, "_torch_tensor_and_context", lambda _model: (lambda batch: batch, contextlib.nullcontext))


def fail_first(manager, error):
    """The card's separation raises ``error``. The CPU try gets a separator of its own."""
    card_separator = getattr(manager, "_init_separator")()

    def raises(_path):
        raise error

    card_separator.separate = raises


REAL_WORKER_MAIN = preprocessing_worker.worker_main


def _copy_for_uvr(path, **_kwargs):
    """The 44.1 kHz copy that the worker makes in the temp folder."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=config.TEMP_DIR) as copy:
        utils.track_file(copy.name)
    return shutil.copy(path, copy.name)


def worker_main(conn):
    """The real worker process with the stand-ins in it."""
    install(providers=os.environ.get(PROVIDERS, "CPUExecutionProvider").split())
    utils.prepare_for_uvr = _copy_for_uvr
    if GIVE_UP_AFTER in os.environ:
        setattr(preprocessing_worker, "_JOIN_SEC", float(os.environ[GIVE_UP_AFTER]))
    REAL_WORKER_MAIN(conn)
