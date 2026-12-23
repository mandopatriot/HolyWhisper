"""IntelWhisperEngine.transcribe with INTEL_SEGMENT_TIMING: what reaches the model, and the times out.

The mask must be exactly what it was (the decode may not change), and segment times move
only where the mask applied. intel_timing's own rules are pinned in test_intel_timing.py.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

SPEECH = [{"start": 1.0, "end": 2.0}]


@pytest.fixture(name="engine")
def fixture_engine(monkeypatch):
    """An engine on mocked OpenVINO whose pipeline returns one segment starting in silence (0.3 s).

    Mask mode: these tests check how the zero-filled mask's times are corrected.
    """
    monkeypatch.setitem(sys.modules, "openvino_genai", mock.MagicMock())
    monkeypatch.setattr("modules.core.config_intel.INTEL_VAD_MODE", "mask")
    module = importlib.reload(importlib.import_module("modules.inference.engines.intel_engine"))
    engine = module.IntelWhisperEngine("/path/to/model", "CPU")
    chunk = SimpleNamespace(start_ts=0.3, end_ts=1.9, text=" Hello there")
    engine.pipeline.generate.return_value = SimpleNamespace(chunks=[chunk], language="en")
    return engine


def _transcribe(engine, setting=True, vad_filter=True, detect=None):
    detector = detect or mock.Mock(return_value=list(SPEECH))
    with (
        mock.patch("modules.core.config_intel_timing.INTEL_SEGMENT_TIMING", setting),
        mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", detector),
    ):
        # The pad is pinned: _vad_tuning would otherwise take it from VAD_SPEECH_PAD_MS.
        audio = np.ones(16000 * 4, dtype=np.float32)
        segments, _ = engine.transcribe(audio, language="en", vad_filter=vad_filter, speech_pad_ms=500)
        return list(segments), detector


def test_a_start_in_the_silenced_audio_moves_to_the_speech_start_less_the_lead(engine):
    (segment,) = _transcribe(engine)[0]
    assert segment.start == pytest.approx(0.7)
    assert segment.end == pytest.approx(1.9)
    assert segment.text == " Hello there"


def test_the_model_hears_the_same_padded_mask_either_way(engine):
    """VAD runs unpadded and the pad is applied by the engine: the mask is today's 0.5-2.5 s."""
    _, detector = _transcribe(engine)
    assert detector.call_args.kwargs["speech_pad_ms"] == 0
    audio = engine.pipeline.generate.call_args[0][0]
    pad_start, pad_end = 8000, 40000
    assert np.all(audio[:pad_start] == 0.0)
    assert np.all(audio[pad_start:pad_end] == 1.0)
    assert np.all(audio[pad_end:] == 0.0)


def test_with_the_setting_off_the_decoders_times_are_returned_untouched(engine):
    padded = [{"start": 0.5, "end": 2.5}]
    (segment,) = _transcribe(engine, setting=False, detect=mock.Mock(return_value=padded))[0]
    assert segment.start == pytest.approx(0.3)


def test_without_vad_nothing_was_silenced_so_nothing_moves(engine):
    (segment,) = _transcribe(engine, vad_filter=False)[0]
    assert segment.start == pytest.approx(0.3)


def test_a_failed_vad_leaves_the_times_alone(engine):
    (segment,) = _transcribe(engine, detect=mock.Mock(side_effect=RuntimeError("vad down")))[0]
    assert segment.start == pytest.approx(0.3)


def test_a_gap_fill_slice_is_corrected_on_its_own_timeline(engine):
    """gap_filling transcribes a slice file and offsets the result: the correction is slice-local."""
    with mock.patch("modules.inference.pipeline.vad.decode_audio", return_value=np.ones(16000 * 4, dtype=np.float32)):
        (segment,) = _transcribe_path(engine, "/tmp/gap-slice.wav")
    assert segment.start == pytest.approx(0.7)


def _transcribe_path(engine, path):
    with (
        mock.patch("modules.core.config_intel_timing.INTEL_SEGMENT_TIMING", True),
        mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", mock.Mock(return_value=list(SPEECH))),
    ):
        segments, _ = engine.transcribe(path, language="en", vad_filter=True, speech_pad_ms=500)
        return list(segments)


def test_extra_speech_regions_are_unmasked_too(engine):
    """SUNG_LINES_RECOVER's sung seconds (3.0-3.5 s) are decoded although the VAD left them out."""
    with (
        mock.patch("modules.core.config_intel_timing.INTEL_SEGMENT_TIMING", True),
        mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", mock.Mock(return_value=list(SPEECH))),
    ):
        audio = np.ones(16000 * 5, dtype=np.float32)
        segments, _ = engine.transcribe(
            audio, language="en", vad_filter=True, speech_pad_ms=200, extra_speech_regions=[{"start": 3.0, "end": 3.5}]
        )
        list(segments)
    heard = engine.pipeline.generate.call_args[0][0]  # with INTEL_WINDOW_PAD_SEC of zeros after it
    expected = np.zeros(len(heard), dtype=np.float32)
    speech, sung = slice(12800, 35200), slice(44800, 59200)  # 0.8-2.2 s and 2.8-3.7 s: each padded by 200 ms
    expected[speech] = 1.0
    expected[sung] = 1.0
    np.testing.assert_array_equal(heard, expected)
    assert "extra_speech_regions" not in engine.pipeline.generate.call_args.kwargs


def test_without_the_vad_the_extra_regions_change_nothing(engine):
    """vad_filter off: no mask to open, and the split points stay the detector's alone."""
    with (
        mock.patch("modules.core.config_intel_timing.INTEL_SEGMENT_TIMING", True),
        mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", mock.Mock(return_value=list(SPEECH))),
        mock.patch.object(engine, "_get_speech_ts_safe", wraps=engine._get_speech_ts_safe) as regions,
    ):
        segments, _ = engine.transcribe(
            np.ones(16000 * 5, dtype=np.float32), language="en", vad_filter=False, extra_speech_regions=[{"start": 3.0, "end": 3.5}]
        )
        list(segments)
    assert regions.call_args.args[1] == []


@pytest.mark.parametrize(
    ("mode", "vad_filter", "setting", "offset"),
    [("mask", True, True, 0.0), ("mask", True, False, 0.0), ("mask", False, True, 0.0), ("compact", True, True, 0.5)],
)
def test_a_first_word_does_not_begin_in_the_pause_before_it(engine, monkeypatch, mode, vad_filter, setting, offset):
    """The word " In" is half a second long: it keeps its end and 0.28 s, on the file's timeline, with large-v3's 0.17 s of lead."""
    monkeypatch.setattr("modules.core.config_intel.INTEL_VAD_MODE", mode)
    monkeypatch.setattr("modules.inference.engines.intel_words.built_for_words", lambda config: True)
    chunk = SimpleNamespace(start_ts=1.0, end_ts=1.8, text=" In about")
    words = [SimpleNamespace(start_ts=0.8, end_ts=1.3, word=" In"), SimpleNamespace(start_ts=1.3, end_ts=1.6, word=" about")]
    engine.pipeline.generate.return_value = SimpleNamespace(chunks=[chunk], words=words, language="en")
    regions = SPEECH if setting else [{"start": 0.5, "end": 2.5}]
    (segment,) = _transcribe(engine, setting=setting, vad_filter=vad_filter, detect=mock.Mock(return_value=list(regions)))[0]
    assert [(round(w.start - offset, 2), round(w.end - offset, 2)) for w in segment.words] == [(1.19, 1.47), (1.47, 1.77)]
    assert segment.start - offset == pytest.approx(1.0)  # the segment's own start


@pytest.mark.parametrize("why", ["the mask", "no vad_filter", "a failed scan"])
def test_a_line_left_open_ends_within_its_window_when_nothing_follows_it(engine, why):
    """The last line of a film, then two minutes of music without text: the line ran to the end of the audio.

    GenAI gives a line the decoder never closed the end -1.0, and no segment for a window without text.
    """
    closed = SimpleNamespace(start_ts=60.0, end_ts=64.0, text=" Is it over?")
    left_open = SimpleNamespace(start_ts=65.0, end_ts=-1.0, text=" We made it.")
    engine.pipeline.generate.return_value = SimpleNamespace(chunks=[closed, left_open], language="en")
    detect = mock.Mock(return_value=[{"start": 60.0, "end": 67.0}])
    if why == "a failed scan":
        detect.side_effect = RuntimeError("vad down")
    with mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", detect):
        segments, _ = engine.transcribe(np.ones(16000 * 200, dtype=np.float32), language="en", vad_filter=why != "no vad_filter")
        assert [(s.start, s.end) for s in segments] == [(60.0, 64.0), (65.0, 95.0)]
