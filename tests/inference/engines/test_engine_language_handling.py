"""How the engines treat language: per-window re-detection.

Split out of test_engine_factory.py, which had grown past the project's module-length
limit. The class here pins behaviour found on real hardware rather than in review, which
fails invisibly in production as a misreported language.
"""


class TestMultilingualWindowDetection:
    """Per-window language re-detection is on for auto-detect, off for explicit requests.

    multilingual=True overrides a requested language: forcing "fr" on Spanish audio
    returns Spanish text while still reporting language="fr" (verified on an RTX 5090).
    Better transcription, but it ignores the caller and misreports the result, so an
    explicit request must keep the single-language path.
    """

    def _engine(self):
        from unittest import mock

        from modules.inference.engines import faster_whisper_engine

        engine = faster_whisper_engine.FasterWhisperEngine.__new__(faster_whisper_engine.FasterWhisperEngine)
        engine.model = mock.MagicMock()
        return engine

    def test_auto_detect_enables_per_window_detection(self):
        engine = self._engine()
        engine.transcribe("clip.wav", language=None)
        assert engine.model.transcribe.call_args.kwargs["multilingual"] is True

    def test_explicit_language_keeps_it_off(self):
        engine = self._engine()
        engine.transcribe("clip.wav", language="fr")
        assert engine.model.transcribe.call_args.kwargs["multilingual"] is False

    def test_caller_can_override_either_way(self):
        engine = self._engine()
        engine.transcribe("clip.wav", language="fr", multilingual=True)
        assert engine.model.transcribe.call_args.kwargs["multilingual"] is True

    def test_a_requests_batch_size_is_dropped_not_forwarded(self):
        """batch_size is for the engine that batches (WhisperX); WhisperModel.transcribe has
        no such argument and would reject the whole call over it."""
        engine = self._engine()
        engine.transcribe("clip.wav", language="fr", batch_size=8)
        assert "batch_size" not in engine.model.transcribe.call_args.kwargs
