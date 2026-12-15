"""intel_window_pad: whole 30 s windows for OpenVINO GenAI, nothing from the padding returned."""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml

from modules.inference.engines import intel_beam, intel_window_pad


def _chunk(start, end, text=" x"):
    return SimpleNamespace(start_ts=start, end_ts=end, text=text, token_ids=[1])


def _word(start, end, word=" x"):
    return SimpleNamespace(start_ts=start, end_ts=end, word=word, token_ids=[1])


def test_a_sliver_past_a_window_gets_one_second_of_zeros():
    """120 s + 171 samples, the length that crashed the word-timestamp pass, gets INTEL_WINDOW_PAD_SEC (1 s)."""
    audio = np.ones(120 * 16000 + 171, dtype=np.float32)
    window_audio, original = intel_window_pad.padded(audio)
    real = len(audio)
    assert len(window_audio) == real + 16000
    assert original == real / 16000
    assert window_audio[:real].all() and not window_audio[real:].any()


def test_the_pad_never_passes_the_next_window_boundary():
    audio = np.ones(119 * 16000 + 8000, dtype=np.float32)
    window_audio, _ = intel_window_pad.padded(audio)
    assert len(window_audio) == 120 * 16000


def test_zero_turns_padding_off():
    audio = np.ones(120 * 16000 + 171, dtype=np.float32)
    with mock.patch.object(intel_window_pad.config_intel, "INTEL_WINDOW_PAD_SEC", 0.0):
        window_audio, _ = intel_window_pad.padded(audio)
    assert window_audio is audio


def test_thirty_seconds_pads_to_the_next_window_as_before():
    """120 s + 171 samples becomes 150 s, all-fixes' whole-window padding."""
    audio = np.ones(120 * 16000 + 171, dtype=np.float32)
    with mock.patch.object(intel_window_pad.config_intel, "INTEL_WINDOW_PAD_SEC", 30.0):
        window_audio, original = intel_window_pad.padded(audio)
    assert len(window_audio) == 150 * 16000
    assert original == (120 * 16000 + 171) / 16000
    real = len(audio)
    assert window_audio[:real].all() and not window_audio[real:].any()


def test_whole_windows_are_left_alone():
    audio = np.ones(60 * 16000, dtype=np.float32)
    window_audio, _ = intel_window_pad.padded(audio)
    assert window_audio is audio


def test_anything_but_an_array_passes_through():
    assert intel_window_pad.padded("clip.wav") == ("clip.wav", 0.0)


def test_chunks_and_words_starting_in_the_padding_are_dropped_and_ends_held():
    """Whisper's "Thank you." in the zeros after the audio never comes back."""
    result = SimpleNamespace(
        chunks=[_chunk(0.0, 5.0, " Hello."), _chunk(118.0, 121.0, " there"), _chunk(120.5, 149.98, " Thank you.")],
        words=[_word(0.2, 0.6), _word(119.5, 120.4), _word(121.0, 121.5)],
        language="<|en|>",
    )
    out = intel_window_pad.trimmed(result, 120.01)
    assert [(c.start_ts, c.end_ts, c.text) for c in out.chunks] == [(0.0, 5.0, " Hello."), (118.0, 120.01, " there")]
    assert [(w.start_ts, w.end_ts) for w in out.words] == [(0.2, 0.6), (119.5, 120.01)]
    assert out.language == "<|en|>"


def test_a_result_without_words_keeps_none():
    out = intel_window_pad.trimmed(SimpleNamespace(chunks=[_chunk(0.0, 1.0)], words=None, language=None), 2.0)
    assert out.words is None and len(out.chunks) == 1


def test_generate_decodes_padded_audio_and_returns_the_trimmed_result():
    engine = SimpleNamespace(device="CPU", pipeline=mock.MagicMock())
    engine.pipeline.generate.return_value = SimpleNamespace(chunks=[_chunk(0.0, 1.0), _chunk(5.5, 6.0)], words=None, language="<|en|>")
    out = intel_beam.generate(engine, np.ones(5 * 16000, dtype=np.float32), SimpleNamespace(num_beams=1))
    assert len(engine.pipeline.generate.call_args[0][0]) == 6 * 16000  # 5 s plus INTEL_WINDOW_PAD_SEC
    assert [c.start_ts for c in out.chunks] == [0.0]


def test_compose_forwards_the_pad_with_the_codes_default():
    """docker-compose.yml passes INTEL_WINDOW_PAD_SEC through, at the code's 1.0 default."""
    compose = yaml.safe_load((Path(__file__).resolve().parents[3] / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "INTEL_WINDOW_PAD_SEC=${INTEL_WINDOW_PAD_SEC:-1.0}" in compose["services"]["whisper-pro-asr"]["environment"]
