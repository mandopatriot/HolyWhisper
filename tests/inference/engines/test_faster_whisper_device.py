"""Regression coverage for the device a loaded faster-whisper engine reports.

The isolated proxy asks the engine which device it settled on, and FasterWhisperEngine had
no answer to give -- so with isolation on, which is the default, the dashboard's inference
chip was always a prediction from configuration rather than a measurement.
"""

import contextlib
from unittest import mock

from modules.inference.engines import extra_speech
from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine


class _Handle:
    def __init__(self, device):
        self.device = device


class _Model:
    def __init__(self, device):
        self.model = _Handle(device)


class TestTheDeviceALoadedEngineReports:
    def _engine(self, model):
        engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
        engine.model = model
        return engine

    def test_the_resolved_device_comes_from_the_ctranslate2_handle(self):
        engine = self._engine(_Model("cuda"))
        assert engine._loaded_device("auto") == "cuda"

    def test_a_request_served_on_the_cpu_is_reported_as_the_cpu(self):
        """A CUDA request on a build without GPU support quietly becomes the CPU."""
        engine = self._engine(_Model("cpu"))
        assert engine._loaded_device("cuda") == "cpu"

    def test_an_unreadable_handle_falls_back_to_the_requested_device(self):
        engine = self._engine(_Model(""))
        assert engine._loaded_device("cuda") == "cuda"

    def test_a_model_without_a_handle_falls_back_to_the_requested_device(self):
        engine = self._engine(object())
        assert engine._loaded_device("cpu") == "cpu"


class TestExtraSpeechRegions:
    """SUNG_LINES_RECOVER's sung seconds reach faster-whisper's VAD, and never its transcribe call."""

    def _engine(self):
        engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
        engine.model = mock.Mock()
        engine.model.transcribe.return_value = ("segments", "info")
        return engine

    def test_the_regions_open_the_vad_hook_around_the_call(self):
        """The library is called inside the hook, without the key."""
        engine = self._engine()
        regions = [{"start": 5.0, "end": 6.0}]
        opened = []
        engine.model.transcribe.side_effect = lambda *_a, **_k: ("segments", list(_OPEN))
        with mock.patch.object(extra_speech, "faster_whisper_vad", side_effect=lambda r: _recording(opened, r)):
            assert engine.transcribe("a.wav", language="en", **{extra_speech.KEY: regions}) == ("segments", [regions])
        assert opened == [regions]
        assert extra_speech.KEY not in engine.model.transcribe.call_args.kwargs

    def test_a_call_decoding_clips_adds_nothing(self):
        """vad_filter off and clips given: faster-whisper's VAD doesn't run, so there is nothing to join to."""
        engine = self._engine()
        opened = []
        with mock.patch.object(extra_speech, "faster_whisper_vad", side_effect=lambda r: _recording(opened, r)):
            engine.transcribe("a.wav", vad_filter=False, clip_timestamps=[0.0, 5.0], **{extra_speech.KEY: [{"start": 1.0, "end": 2.0}]})
        assert opened == [[]]

    def test_clips_alone_are_enough_to_add_nothing(self):
        """vad_filter left on but clips given: faster-whisper decodes the clips and skips its VAD."""
        engine = self._engine()
        opened = []
        with mock.patch.object(extra_speech, "faster_whisper_vad", side_effect=lambda r: _recording(opened, r)):
            engine.transcribe("a.wav", clip_timestamps=[0.0, 5.0], **{extra_speech.KEY: [{"start": 1.0, "end": 2.0}]})
        assert opened == [[]]

    def test_no_regions_is_the_call_it_always_was(self):
        """Nothing in the call: an empty hook, and the same library arguments."""
        engine = self._engine()
        opened = []
        with mock.patch.object(extra_speech, "faster_whisper_vad", side_effect=lambda r: _recording(opened, r)):
            engine.transcribe("a.wav", language="en")
        assert opened == [[]]
        assert engine.model.transcribe.call_args.kwargs["vad_filter"] is True


_OPEN: list = []  # what the stand-in hook has open right now


@contextlib.contextmanager
def _recording(opened, regions):
    """A stand-in for the hook: records what it was opened with, and holds it open in _OPEN."""
    opened.append(regions)
    _OPEN.append(regions)
    try:
        yield
    finally:
        _OPEN.remove(regions)


class TestTheVadHookIsCheckedAtLoad:
    """A faster-whisper update that moved the VAD hook is reported when the engine loads, not silently."""

    def _load(self, recover, speech=0.0):
        with (
            mock.patch("modules.inference.engines.faster_whisper_engine._init_whisper_model", return_value=_Model("cpu")),
            mock.patch("modules.core.config_sung.SUNG_LINES_RECOVER", recover),
            mock.patch("modules.core.config_sung.SUNG_LINES_RECOVER_SPEECH", speech),
            mock.patch.object(extra_speech, "faster_whisper_reachable") as reachable,
        ):
            FasterWhisperEngine("model", device="cpu")
        return reachable

    def test_with_recovery_on_the_hook_is_checked(self):
        """SUNG_LINES_RECOVER above 0: one check at load."""
        assert self._load(0.1).call_count == 1

    def test_with_only_speech_recovery_on_the_hook_is_checked(self):
        """SUNG_LINES_RECOVER_SPEECH above 0 with the sung seconds off: the speech stretches need the hook too."""
        assert self._load(0.0, 0.3).call_count == 1

    def test_with_recovery_off_nothing_is_checked(self):
        """Both at 0: faster-whisper's internals are none of this engine's business."""
        assert self._load(0.0).call_count == 0
