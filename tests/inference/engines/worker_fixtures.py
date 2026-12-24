"""A trivial worker used to exercise the generic channel without loading an engine.

Lives in an importable module because ``spawn`` re-imports the target by reference in
the child; a locally-defined function could not be pickled.
"""

import itertools
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from modules.inference.engines import inference_worker, worker_runtime


def _echo(value):
    return {"echo": value, "pid": os.getpid()}


def _boom():
    raise ValueError("handler exploded")


def _die():
    os._exit(1)  # simulate a native crash, bypassing normal teardown


def _count(total, delay=0.0):
    for i in range(total):
        if delay:
            time.sleep(delay)
        yield {"event": "segment", "index": i}


def _boom_stream():
    """Emit one event, then fail -- the mid-stream error terminator.

    One event first, deliberately: a handler that raises before yielding anything never
    reaches the streaming path at all, so it would exercise the plain call error instead of
    the "error" event the parent's stream loop has to recognise as terminal.
    """
    yield {"event": "segment", "index": 0}
    raise ValueError("stream exploded")


def worker_main(conn):
    worker_runtime.serve(
        conn,
        handlers={"echo": _echo, "boom": _boom, "die": _die},
        stream_handlers={"count": _count, "boom_stream": _boom_stream},
    )


class _FakeEngine:
    """Stands in for a real engine so the worker's streaming path can be tested
    without loading multi-gigabyte weights."""

    def __init__(self, segment_count=3):
        self.segment_count = segment_count
        self.unloaded = False

    def transcribe(self, audio_path, **params):
        info = SimpleNamespace(language="es", language_probability=0.87, duration=12.5, all_language_probs=[("es", 0.87), ("en", 0.1)])

        def _segments():
            for i in range(self.segment_count):
                time.sleep(0.01)
                yield SimpleNamespace(start=float(i), end=float(i + 1), text=f"segment {i}", words=None)

        return _segments(), info

    def detect_language(self, audio):
        return "es", 0.91, [("es", 0.91)]

    def unload(self):
        self.unloaded = True


def _fake_load_model(engine_type, model_id, unit, env=None):
    """Register a fake engine, bypassing engine_factory but keeping the real pool."""
    for key, value in (env or {}).items():
        os.environ[key] = value
    handle = unit["id"]
    inference_worker._ENGINES[handle] = _FakeEngine(segment_count=int(model_id) if model_id.isdigit() else 3)
    return handle


def _isolation_env_seen(handle, name):
    """Report an env var as the worker process sees it, to prove isolation took effect."""
    return os.environ.get(name)


def engine_worker_main(conn):
    """Worker exercising inference_worker's real streaming handlers with a fake engine."""
    worker_runtime.serve(
        conn,
        handlers={
            "load_model": _fake_load_model,
            "unload_model": inference_worker._unload_model,
            "unload_all": inference_worker._unload_all,
            "loaded_handles": inference_worker._loaded_handles,
            "isolation_env_seen": _isolation_env_seen,
        },
        stream_handlers={"transcribe": inference_worker._transcribe},
    )


class PieceEngine:
    """An engine that hands over the lines of one piece at once, a line a second, as INTEL-WHISPER does with a chunk.

    The audio file holds the second of the film it begins at. The model id is ``lines:lines of a piece:held:tenths of a
    second a piece takes``: with ``held`` the last line of a piece only comes with the next
    piece, as intel_timing holds a line back until it knows the next start.
    """

    device = "CPU"

    def __init__(self, model_id):
        self.film, self.piece, self.held, seconds = (int(part) for part in model_id.split(":"))
        self.seconds = seconds / 10

    def transcribe(self, audio_path, **_params):
        """The lines from where the file begins, on the file's own timeline."""
        begin = int(float(Path(audio_path).read_text(encoding="utf-8")))
        return self._lines(begin), SimpleNamespace(language="en", language_probability=1.0, duration=float(self.film - begin))

    def _lines(self, begin):
        waiting = []
        for number, piece in enumerate(itertools.batched(range(begin, self.film), self.piece)):
            worker_runtime.before_next_piece(number)
            time.sleep(self.seconds)
            waiting += piece
            last = piece[-1] == self.film - 1
            ready, waiting = (waiting, []) if last or not self.held else (waiting[:-1], waiting[-1:])
            yield from (SimpleNamespace(start=float(i - begin), end=i - begin + 1.0, text=f"line {i}", words=None) for i in ready)


def _load_piece_engine(engine_type, model_id, unit, env=None):
    inference_worker._ENGINES[unit["id"]] = PieceEngine(model_id)
    return unit["id"]


def piece_worker_main(conn):
    """A worker with a :class:`PieceEngine`."""
    worker_runtime.serve(
        conn,
        handlers={"load_model": _load_piece_engine, "unload_all": inference_worker._unload_all},
        stream_handlers={"transcribe": inference_worker._transcribe},
    )


#: Speech from 1 s to 2 s, and again from 2.24 s.
_SPEECH_VALUES = [0.01] * 31 + [0.9] * 31 + [0.02] * 8 + [0.9] * 30
_STEP = 512


def fake_detector() -> SimpleNamespace:
    """``faster_whisper.vad`` as 1.2.1 builds it: the regions come from the values of ``get_vad_model()``'s model."""
    detector = SimpleNamespace(runs=0)

    def _model(audio):
        detector.runs += 1
        assert len(audio) == len(_SPEECH_VALUES) * _STEP
        return np.array(_SPEECH_VALUES, dtype=np.float32).reshape(-1, 1)

    def _regions(audio, _options=None):
        values = detector.get_vad_model()(audio)
        return [{"start": int(np.argmax(values >= 0.5)) * _STEP, "end": len(audio)}]

    detector.get_vad_model = lambda: _model
    detector.get_speech_timestamps = _regions
    return detector


class ScanningEngine:
    """An engine that scans the audio before it returns, as INTEL-WHISPER and FASTER-WHISPER do."""

    device = "CPU"

    def __init__(self, engine_type=""):
        self.engine_type = engine_type

    def transcribe(self, _audio_path, **params):
        """One line of two equally long words, whose last word ends as the first stretch of speech does.

        With the prompt "late" the line itself starts 0.6 s after its first word.
        """
        sys.modules["faster_whisper.vad"].get_speech_timestamps(np.zeros(len(_SPEECH_VALUES) * _STEP, dtype=np.float32))
        info = SimpleNamespace(language="en", language_probability=1.0, duration=3.2)
        words = [SimpleNamespace(start=1.0, end=1.5, word=" Good"), SimpleNamespace(start=1.5, end=2.0, word=" one.")]
        start = 1.6 if params.get("initial_prompt") == "late" else 1.0
        return iter([SimpleNamespace(start=start, end=2.0, text=" Good one.", words=words)]), info


def _load_scanning_engine(engine_type, model_id, unit, env=None):
    inference_worker._ENGINES[unit["id"]] = ScanningEngine()
    return unit["id"]


def _scans():
    """How often this process ran the detector."""
    return sys.modules["faster_whisper.vad"].runs


def scanning_worker_main(conn):
    """A worker whose engine scans the audio with :func:`fake_detector`."""
    sys.modules["faster_whisper.vad"] = fake_detector()
    worker_runtime.serve(
        conn,
        handlers={"load_model": _load_scanning_engine, "unload_all": inference_worker._unload_all, "scans": _scans},
        stream_handlers={"transcribe": inference_worker._transcribe},
    )
