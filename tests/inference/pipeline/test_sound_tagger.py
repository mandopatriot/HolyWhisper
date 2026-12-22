"""sound_tagger: the numpy MobileNetV2 against the PyTorch model, and the windows it reads."""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.inference.pipeline import sound_tagger
from tests.inference.pipeline import sung_reference

_REFERENCE = Path(__file__).resolve().parents[2] / "fixtures" / "sung_models" / "tagger_reference.npz"


@pytest.fixture(scope="module", name="weights")
def _weights():
    return sung_reference.tagger_weights()


def test_the_forward_pass_matches_the_pytorch_model(weights):
    """All 527 probabilities for three clips, against PANNs MobileNetV2 loaded with the same arrays."""
    reference = np.load(_REFERENCE)["probabilities"]
    probabilities = sound_tagger._forward(weights, sung_reference.tagger_clips())
    assert probabilities.shape == (3, 527)
    assert 0.04 < reference.min() and reference.max() < 0.98  # spread over (0, 1), so a wrong layer shows
    assert np.abs(probabilities - reference).max() < 1e-5


def test_the_log_mel_matches_torchlibrosa(weights):
    """Every 20th frame and 8th mel bin of the front end, in dB."""
    reference = np.load(_REFERENCE)["logmel"]
    logmel = sound_tagger._logmel(weights, sung_reference.tagger_clips())
    assert logmel.shape == (3, 201, 64)
    assert np.abs(logmel[:, ::20, ::8] - reference).max() < 1e-3


def test_one_wrong_layer_would_fail_the_parity(weights):
    """The reference is sensitive: flipping one depthwise kernel moves the output well past the tolerance."""
    broken = dict(weights)
    broken["features.9.conv.3.weight"] = -weights["features.9.conv.3.weight"]
    reference = np.load(_REFERENCE)["probabilities"]
    assert np.abs(sound_tagger._forward(broken, sung_reference.tagger_clips()) - reference).max() > 1e-3


def test_tags_are_speech_and_singing_for_every_second(weights):
    """3.2 s of audio is 4 steps; Singing is the highest of the singing classes."""
    audio = np.zeros(int(3.2 * 16000), dtype=np.float32)
    probabilities = np.zeros((4, 527), dtype=np.float32)
    probabilities[:, 0] = 0.6
    probabilities[:, 27], probabilities[:, 33], probabilities[:, 36] = 0.1, 0.4, 0.2
    with mock.patch.object(sound_tagger, "_forward", return_value=probabilities) as forward:
        tags = sound_tagger.tags(audio, weights)
    assert forward.call_args.args[1].shape == (4, 64000)
    assert tags.shape == (4, 2)
    assert np.allclose(tags, [0.6, 0.4])


def test_no_audio_gives_no_tags(weights):
    """Nothing to read, nothing to run."""
    assert sound_tagger.tags(np.zeros(0, dtype=np.float32), weights).shape == (0, 2)


def test_long_audio_is_read_in_batches_of_64_windows(weights):
    """100 s is 100 steps: two batches, never the whole file at 32 kHz."""
    sizes = [clips.shape for clips in sound_tagger._clip_batches(np.zeros(100 * 16000, dtype=np.float32), 100, 32000)]
    assert sizes == [(64, 64000), (36, 64000)]


def test_the_clips_per_pass_do_not_move_the_tags(weights):
    """Every window is read alone: the same tags a few at a time or all together."""
    audio = np.random.default_rng(5).normal(0.0, 0.1, 6 * 16000).astype(np.float32)
    tags = sound_tagger.tags(audio, weights)
    with mock.patch.object(sound_tagger, "_PASS", 64):
        assert np.abs(sound_tagger.tags(audio, weights) - tags).max() < 1e-5


def test_the_tagger_runs_on_one_blas_thread_and_two_requests_share_the_limit(weights):
    """The limit is set before the first forward pass, and restored once, by the last request out."""
    limits = mock.Mock()
    limits.return_value.__exit__ = mock.Mock()

    def _forward(_weights, clips):
        limits.assert_called_once_with(limits=1, user_api="blas")
        with sound_tagger._ONE_BLAS_THREAD:  # a second request, in and out while the first works
            pass
        limits.return_value.__exit__.assert_not_called()
        return np.zeros((len(clips), 527), dtype=np.float32)

    with (
        mock.patch.object(sound_tagger, "_forward", side_effect=_forward),
        mock.patch.object(sound_tagger.importlib, "import_module", return_value=mock.Mock(threadpool_limits=limits)),
    ):
        assert len(sound_tagger.tags(np.zeros(16000, dtype=np.float32), weights)) == 1
    limits.return_value.__exit__.assert_called_once()


def test_without_threadpoolctl_the_tagger_still_runs(weights):
    """No limit, no failure."""
    with mock.patch.object(sound_tagger.importlib, "import_module", side_effect=ImportError):
        assert sound_tagger.tags(np.zeros(16000, dtype=np.float32), weights).shape == (1, 2)


def test_each_window_is_two_seconds_centred_on_its_second():
    """A click at 5.5 s sits in the middle of window 5, and at the edges of windows 4 and 7."""
    audio = np.zeros(10 * 16000, dtype=np.float32)
    audio[int(5.5 * 16000)] = 1.0
    (clips,) = list(sound_tagger._clip_batches(audio, 10, 32000))
    peaks = np.abs(clips).argmax(axis=1) / 32000.0
    assert peaks[5] == pytest.approx(1.0, abs=0.001)
    assert peaks[4] == pytest.approx(2.0, abs=0.001) and peaks[7] == pytest.approx(0.0, abs=0.001)
    assert np.abs(clips[2]).max() < 1e-3 and np.abs(clips[8]).max() < 1e-3


def test_windows_past_either_end_are_padded_with_silence():
    """Two seconds of audio: window 0 starts half a second before it, window 1 ends half a second after it."""
    audio = np.ones(2 * 16000, dtype=np.float32)
    (clips,) = list(sound_tagger._clip_batches(audio, 2, 32000))

    def part(clip, start_sec, end_sec):
        first, last = int(start_sec * 32000), int(end_sec * 32000)
        return clip[first:last]

    assert np.abs(part(clips[0], 0.0, 0.45)).max() < 1e-2
    assert part(clips[0], 0.7, 1.9).mean() == pytest.approx(1.0, abs=0.01)
    assert part(clips[1], 0.1, 1.3).mean() == pytest.approx(1.0, abs=0.01)
    assert np.abs(part(clips[1], 1.55, 2.0)).max() < 1e-2


def test_upsampling_doubles_the_rate_and_keeps_the_signal():
    """A 1 kHz tone at 16 kHz comes out as a 1 kHz tone at 32 kHz, same level."""
    t = np.arange(16000) / 16000.0
    wide = sound_tagger._upsample(np.sin(2 * np.pi * 1000 * t).astype(np.float32))
    expected = np.sin(2 * np.pi * 1000 * np.arange(32000) / 32000.0)
    assert len(wide) == 32000
    assert np.abs(wide[500:-500] - expected[500:-500]).max() < 0.01


def test_a_slice_past_the_ends_is_zero_filled():
    """Before the start, past the end, and wholly outside."""
    audio = np.arange(1, 6, dtype=np.float32)
    assert list(sound_tagger._slice_padded(audio, -2, 4)) == [0, 0, 1, 2]
    assert list(sound_tagger._slice_padded(audio, 3, 4)) == [4, 5, 0, 0]
    assert list(sound_tagger._slice_padded(audio, 9, 2)) == [0, 0]


def test_a_segments_tags_are_the_mean_over_the_seconds_it_covers():
    """Whole steps from the one the segment starts in to the one it ends in."""
    steps = np.array([[0.1, 0.0], [0.3, 0.2], [0.5, 0.4], [0.7, 0.6]])
    segments = [
        {"start": 1.0, "end": 3.0},
        {"start": 1.2, "end": 1.4},
        {"start": 3.8, "end": 18.0},
        {"start": 60.0, "end": 62.0},
        {"start": 2.0},
    ]
    tags = sound_tagger.segment_tags(steps, segments)
    assert np.allclose(tags[0], [0.4, 0.3])  # steps 1 and 2
    assert np.allclose(tags[1], [0.3, 0.2])  # a short segment still gets its own step
    assert np.allclose(tags[2], [0.7, 0.6])  # to the end of the tags
    assert np.allclose(tags[3], [0.7, 0.6])  # past the end: the last step
    assert np.allclose(tags[4], [0.5, 0.4])  # no end: the step it starts in


def test_segment_tags_without_any_steps_are_zero():
    """No tags at all: every segment reads as neither speech nor singing."""
    assert sound_tagger.segment_tags(np.zeros((0, 2)), [{"start": 0.0, "end": 1.0}]).tolist() == [[0.0, 0.0]]


def _tensor(array, floating=True):
    """A stand-in for a torch tensor: a dtype flag and numpy()."""
    return SimpleNamespace(dtype=SimpleNamespace(is_floating_point=floating), numpy=lambda: np.asarray(array))


def test_weights_are_read_as_tensors_only_and_the_unused_ones_left_out():
    """weights_only=True; integer counters and the checkpoint's own STFT kernels are dropped."""
    state = {
        "fc1.bias": _tensor(np.ones(3, dtype=np.float64)),
        "bn0.num_batches_tracked": _tensor(np.array(7), floating=False),
        "spectrogram_extractor.stft.conv_real.weight": _tensor(np.ones(2)),
    }
    torch = mock.MagicMock()
    torch.load.return_value = {"model": state}
    with mock.patch.object(sound_tagger.importlib, "import_module", return_value=torch) as importer:
        weights = sound_tagger.load_weights("/models/tagger.pth")
    importer.assert_called_once_with("torch")
    torch.load.assert_called_once_with("/models/tagger.pth", map_location="cpu", weights_only=True)
    assert list(weights) == ["fc1.bias"] and weights["fc1.bias"].dtype == np.float32


def test_the_pause_hook_runs_after_every_batch(weights):
    """100 s of audio is two batches: two chances to yield to a priority request."""
    pause = mock.Mock()
    with mock.patch.object(sound_tagger, "_forward", side_effect=lambda _weights, clips: np.zeros((len(clips), 527), dtype=np.float32)):
        tags = sound_tagger.tags(np.zeros(100 * 16000, dtype=np.float32), weights, pause)
    assert tags.shape == (100, 2) and pause.call_count == 2


def test_a_half_second_step_reads_twice_as_many_windows(weights):
    """3.2 s of audio is 7 half seconds, each still a 2 s window."""
    audio = np.zeros(int(3.2 * 16000), dtype=np.float32)
    with mock.patch.object(
        sound_tagger, "_forward", side_effect=lambda _weights, clips: np.zeros((len(clips), 527), dtype=np.float32)
    ) as forward:
        tags = sound_tagger.tags(audio, weights, None, 0.5)
    assert forward.call_args.args[1].shape == (7, 64000) and tags.shape == (7, 2)


def test_a_half_second_window_is_centred_on_its_half_second():
    """A click at 5.25 s sits in the middle of window 10, and at the edges of windows 9 and 12."""
    audio = np.zeros(10 * 16000, dtype=np.float32)
    audio[int(5.25 * 16000)] = 1.0
    (clips,) = list(sound_tagger._clip_batches(audio, 20, 16000))
    peaks = np.abs(clips).argmax(axis=1) / 32000.0
    assert peaks[10] == pytest.approx(1.0, abs=0.001)
    assert peaks[9] == pytest.approx(1.5, abs=0.001) and peaks[12] == pytest.approx(0.0, abs=0.001)


def test_segment_tags_follow_the_step_they_were_made_with():
    """With half-second tags, a segment from 0.5 s to 1.5 s covers steps 1 and 2."""
    steps = np.array([[0.1, 0.0], [0.3, 0.2], [0.5, 0.4], [0.7, 0.6]])
    tags = sound_tagger.segment_tags(steps, [{"start": 0.5, "end": 1.5}, {"start": 1.9, "end": 9.0}], 0.5)
    assert np.allclose(tags[0], [0.4, 0.3]) and np.allclose(tags[1], [0.7, 0.6])
