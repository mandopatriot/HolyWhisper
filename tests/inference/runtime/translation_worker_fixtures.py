"""A fake engine that answers with the name of its model, and a worker that runs it, for test_translation_resume.py.

Lives in an importable module because ``spawn`` re-imports the worker's target by reference in the child.
"""

import sys
from types import SimpleNamespace

from modules.core import whisper_family
from modules.inference.engines import inference_worker


class NamedEngine:
    """One loaded model: every line it returns is the file and the model's name, every detected language the name."""

    def __init__(self, engine_type, model_id, unit):
        self.engine_type = engine_type
        self.model = "turbo" if whisper_family.is_turbo(model_id) else "large-v3"

    def transcribe(self, audio_path, **params):
        """One line of ten seconds, in a file of a minute."""
        info = SimpleNamespace(language="de", language_probability=0.9, duration=60.0)
        return iter([SimpleNamespace(start=0.0, end=10.0, text=f"{audio_path} on {self._loaded()}", words=None)]), info

    def detect_language(self, audio):
        """The model's name in place of a language."""
        return self._loaded(), 0.9, []

    def unload(self):
        """Give the model back; like the real engines, this one can't answer afterwards."""
        self.model = None

    def _loaded(self):
        if self.model is None:
            raise RuntimeError("pipeline not initialized")
        return self.model


def worker_main(conn):
    """The real inference worker, with the engine factory and the audio decoder replaced."""
    sys.modules["modules.inference.engines.engine_factory"] = SimpleNamespace(create_engine=NamedEngine)
    sys.modules["modules.inference.pipeline.vad"] = SimpleNamespace(decode_audio=lambda path: path)
    inference_worker.worker_main(conn)
