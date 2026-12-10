"""The whole-file fallback detects from the first speech, not from 0 s.

Every engine reads one 30 s window for language ID. Handed a whole file, that window used to
be the opening 30 s, so a file opening on silence, music or a logo was identified from that.
"""

from __future__ import annotations

from unittest import mock

import pytest

from modules.inference.pipeline import language_detection_core as ldc
from modules.inference.runtime import model_manager

SPEECH_AT_31 = [{"start": 31.0, "end": 40.0}, {"start": 45.0, "end": 60.0}]


class _Isolated:
    """Duck-types the isolated proxy: handed a path, records what it was given."""

    IS_ISOLATED_ENGINE = True

    def __init__(self):
        self.detect_calls = []

    def detect_language(self, audio):
        """Record the input and answer English."""
        self.detect_calls.append(audio)
        return "en", 0.97, [("en", 0.97)]


class _InProcess:
    """An in-process engine: handed samples, records them."""

    def __init__(self):
        self.detect_calls = []

    def detect_language(self, audio):
        """Record the samples and answer English."""
        self.detect_calls.append(list(audio))
        return "en", 0.9, [("en", 0.9)]


@pytest.fixture(name="window_file")
def fixture_window_file(tmp_path, monkeypatch):
    """extract_slice_to_file writes a real file the test can watch being removed."""
    path = tmp_path / "window.wav"

    def extract(_source, _start, _duration):
        path.write_bytes(b"RIFF")
        return str(path)

    extract_mock = mock.Mock(side_effect=extract)
    monkeypatch.setattr(ldc.vad, "extract_slice_to_file", extract_mock)
    return path, extract_mock


class TestFirstSpeechStart:
    """Where the window starts."""

    def test_the_first_region_start(self):
        """The first region start."""
        assert ldc.first_speech_start(SPEECH_AT_31) == 31.0

    @pytest.mark.parametrize("speech_ts", [None, []])
    def test_zero_when_the_vad_found_none_or_was_skipped(self, speech_ts):
        """Zero when the vad found none or was skipped."""
        assert ldc.first_speech_start(speech_ts) == 0.0


class TestSpeechWindow:
    """The window itself: pass-through, file slice, sample slice."""

    @pytest.mark.parametrize("audio", ["/clip.wav", [0.0, 1.0]])
    def test_at_zero_the_input_passes_through(self, audio, window_file):
        """At zero the input passes through."""
        _, extract = window_file
        with ldc.speech_window(audio, 0.0) as window:
            assert window is audio
        extract.assert_not_called()

    def test_a_path_is_cut_to_one_window_from_the_start_and_removed_after(self, window_file):
        """A path is cut to one window from the start and removed after."""
        path, extract = window_file
        with ldc.speech_window("/clip.wav", 31.0) as window:
            assert window == str(path)
            assert path.exists()
        extract.assert_called_once_with("/clip.wav", 31.0, ldc.LANGUAGE_WINDOW_SEC)
        assert not path.exists()

    def test_the_window_file_is_removed_when_detection_raises(self, window_file):
        """The window file is removed when detection raises."""
        path, _ = window_file
        with pytest.raises(RuntimeError), ldc.speech_window("/clip.wav", 5.0):
            raise RuntimeError("engine died")
        assert not path.exists()

    def test_a_window_file_already_gone_is_not_an_error(self, window_file):
        """A window file already gone is not an error."""
        path, _ = window_file
        with ldc.speech_window("/clip.wav", 5.0):
            path.unlink()

    def test_samples_are_sliced_to_one_window_from_the_start(self, monkeypatch):
        """Samples are sliced to one window from the start."""
        monkeypatch.setattr(ldc, "LANGUAGE_WINDOW_SEC", 0.001)  # 16 samples at 16 kHz
        samples = list(range(100))
        with ldc.speech_window(samples, 0.002) as window:
            assert window == list(range(32, 48))


class TestCoreFromFirstSpeech:
    """run_language_detection_core with from_first_speech."""

    def test_an_isolated_engine_is_handed_the_window_from_the_first_speech(self, monkeypatch, window_file):
        """An isolated engine is handed the window from the first speech."""
        path, extract = window_file
        monkeypatch.setattr(ldc, "_get_ld_speech_ts", lambda _a: SPEECH_AT_31)
        model = _Isolated()

        result = ldc.run_language_detection_core(model, "/clip.wav", from_first_speech=True)

        assert model.detect_calls == [str(path)]
        extract.assert_called_once_with("/clip.wav", 31.0, ldc.LANGUAGE_WINDOW_SEC)
        assert result["detected_language"] == "en"
        assert result["speech_duration"] == pytest.approx(24.0), "speech is still counted over the whole file"
        assert not path.exists()

    def test_an_in_process_engine_gets_the_window_samples(self, monkeypatch):
        """An in process engine gets the window samples."""
        monkeypatch.setattr(ldc, "_get_ld_speech_ts", lambda _a: [{"start": 0.002, "end": 0.004}])
        monkeypatch.setattr(ldc, "LANGUAGE_WINDOW_SEC", 0.001)
        monkeypatch.setattr(ldc, "_sanitized_or_original", lambda a: a)
        model = _InProcess()

        ldc.run_language_detection_core(model, list(range(100)), from_first_speech=True)

        assert model.detect_calls == [list(range(32, 48))]

    def test_speech_from_the_start_keeps_the_input_as_it_was(self, monkeypatch, window_file):
        """Speech from the start keeps the input as it was."""
        _, extract = window_file
        monkeypatch.setattr(ldc, "_get_ld_speech_ts", lambda _a: [{"start": 0.0, "end": 9.0}])
        model = _Isolated()

        ldc.run_language_detection_core(model, "/clip.wav", from_first_speech=True)

        assert model.detect_calls == ["/clip.wav"]
        extract.assert_not_called()

    def test_without_the_flag_the_input_is_untouched(self, monkeypatch, window_file):
        """Montage votes, batch windows and gap-fill keep reading their input from 0 s."""
        _, extract = window_file
        monkeypatch.setattr(ldc, "_get_ld_speech_ts", lambda _a: SPEECH_AT_31)
        model = _Isolated()

        ldc.run_language_detection_core(model, "/clip.wav")

        assert model.detect_calls == ["/clip.wav"]
        extract.assert_not_called()

    def test_no_speech_still_answers_without_the_engine(self, monkeypatch, window_file):
        """No speech still answers without the engine."""
        _, extract = window_file
        monkeypatch.setattr(ldc, "_get_ld_speech_ts", lambda _a: [])
        model = _Isolated()

        result = ldc.run_language_detection_core(model, "/clip.wav", from_first_speech=True)

        assert result["confidence"] == 0.0
        assert not model.detect_calls
        extract.assert_not_called()

    def test_skipped_vad_reads_from_zero(self, window_file):
        """Skipped vad reads from zero."""
        _, extract = window_file
        model = _Isolated()

        ldc.run_language_detection_core(model, "/clip.wav", skip_vad=True, from_first_speech=True)

        assert model.detect_calls == ["/clip.wav"]
        extract.assert_not_called()


def test_the_whole_file_fallback_asks_for_the_first_speech_window(monkeypatch):
    """The whole file fallback asks for the first speech window."""
    model_manager.MODEL_POOL["CPU"] = mock.MagicMock()
    monkeypatch.setattr(ldc.scheduler, "update_task_metadata", lambda **_k: None)
    with mock.patch.object(model_manager, "run_language_detection_core", return_value={"detected_language": "en"}) as core:
        model_manager.run_language_detection("/clip.wav")
    assert core.call_args.args[1] == "/clip.wav"
    assert core.call_args.kwargs == {"from_first_speech": True}
