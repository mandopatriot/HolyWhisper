"""Speech and Singing over time: a small AudioSet tagger (PANNs MobileNetV2) run in numpy.

The sung-lines rule (``sung_rule``) needs to know which segments are sung. Silero, the VAD,
rejects most singing even on an isolated vocal stem (7-67% of sung subtitle cues found), and
the level of music under a voice flags 9-30% of spoken lines. A sound-event tagger trained on
AudioSet separates the two: sung against spoken cues, AUC 0.96-1.00 per title on six titles.

The model is MobileNetV2 from "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio
Pattern Recognition" (Kong et al., 2020; code MIT, weights CC BY 4.0; NOTICE.md). Its 4 M
parameters answer once per clip, so it reads a 2 s window centred on every step: a second
by default (SUNG_LINES_TAGGER_STEP_SEC). A window every half second told sung from spoken
cues no better (AUC within 0.004 on every title) and kept six more scene lines of 582, at
twice the work. The forward pass is written out here in numpy from the checkpoint's own
arrays -- the network is a short stack of 1x1 and 3x3 depthwise convolutions -- and matches
the PyTorch model to 1e-6 on real audio, without building a torch module in the server process.
It reads a few windows at a time, so the arrays stay in the CPU's cache, on one BLAS thread: the
matrix products are small, and OpenBLAS's threads spend longer waiting for each other than
working, the more so when other work wants the cores.

Audio comes in at 16 kHz, as the pipeline decodes it, and is doubled to the model's 32 kHz
with a half-band filter; against librosa's resampler the Singing/Speech ratio moved 0.02-0.03
on average (the rule's threshold sits at -0.75).
"""

from __future__ import annotations

import contextlib
import importlib
import threading
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

#: The default spacing of the tags; SUNG_LINES_TAGGER_STEP_SEC (config_sung) may halve it.
STEP_SEC = 1.0
_RATE = 32000
_WINDOW = 2 * _RATE
_N_FFT, _HOP = 1024, 320
_BATCH = 64
#: Clips per forward pass: small enough for the arrays to stay in the CPU's cache.
_PASS = 4
#: AudioSet class indexes: Speech; Singing, Choir, Male/Female/Child singing, Rapping.
_SPEECH, _SINGING = 0, (27, 28, 32, 33, 34, 36)
#: AudioSet's Music class, which selective isolation reads (selective_isolation.py).
_MUSIC = 137
#: Expansion, blocks and first stride of each stage: the published MobileNetV2 table.
_STAGES = ((1, 1, 1), (6, 2, 2), (6, 3, 2), (6, 4, 2), (6, 3, 2), (6, 3, 1), (6, 1, 1))
_HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_N_FFT) / _N_FFT)).astype(np.float32)
_TAPS = 127
_HALF_BAND = (np.sinc((np.arange(_TAPS) - _TAPS // 2) / 2.0) * np.kaiser(_TAPS, 8.0)).astype(np.float32)


def load_weights(path: str) -> dict:
    """The checkpoint's arrays by name. Read as tensors only (``weights_only``), never unpickled as code."""
    torch = importlib.import_module("torch")
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    return {name: value.numpy().astype(np.float32) for name, value in state.items() if _is_used(name, value)}


def _is_used(name: str, value: Any) -> bool:
    """Float arrays, without the checkpoint's own STFT kernels (the FFT below replaces them)."""
    return bool(value.dtype.is_floating_point) and not name.startswith("spectrogram_extractor")


def tags(
    audio: np.ndarray, weights: dict, pause: Optional[Callable[[], Any]] = None, step_sec: float = STEP_SEC, *, music: bool = False
) -> np.ndarray:
    """``(steps, 2)``: Speech and Singing probability for every ``step_sec`` of 16 kHz mono ``audio``.

    ``music`` adds a third column, AudioSet's Music, from the same forward pass. ``pause`` is
    called after every batch of 64 windows, so a film's worth of tagging can yield to a priority
    request the way decoding does.
    """
    pick, width = _PICKS[bool(music)]
    step = int(round(step_sec * _RATE))
    steps = int(np.ceil(len(audio) / (step // 2)))
    rows = []
    for clips in _clip_batches(np.asarray(audio, dtype=np.float32), steps, step):
        with _ONE_BLAS_THREAD:
            rows.append(pick(weights, clips))
        if pause is not None:
            pause()
    return np.concatenate(rows) if rows else np.zeros((0, width), dtype=np.float32)


class _OneBlasThread:
    """While any thread is inside, numpy's BLAS runs on one thread; the last one out restores the limit.

    The limit belongs to the process, so two requests tagging at once must not restore each other's.
    Without threadpoolctl (it comes with scikit-learn) nothing is limited.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inside = 0
        self._limit: Any = None

    def __enter__(self) -> None:
        with self._lock:
            if self._inside == 0:
                self._limit = _blas_limit()
            self._inside += 1

    def __exit__(self, *_exc: Any) -> None:
        with self._lock:
            self._inside -= 1
            if self._inside == 0:
                self._limit.__exit__(None, None, None)


def _blas_limit() -> Any:
    try:
        return importlib.import_module("threadpoolctl").threadpool_limits(limits=1, user_api="blas")
    except ImportError:
        return contextlib.nullcontext()


_ONE_BLAS_THREAD = _OneBlasThread()


def segment_tags(step_tags: np.ndarray, segments: Sequence[Any], step_sec: float = STEP_SEC) -> np.ndarray:
    """``(n, 2)``: each segment's mean Speech and Singing over the steps (``step_sec`` each) it covers."""
    out = np.zeros((len(segments), 2), dtype=np.float64)
    if len(step_tags) == 0:
        return out
    for k, segment in enumerate(segments):
        start = float(segment.get("start") or 0.0)
        first = min(int(start / step_sec), len(step_tags) - 1)
        last = max(first + 1, int(np.ceil(float(segment.get("end") or start) / step_sec)))
        out[k] = step_tags[first:last].mean(axis=0)
    return out


def _clip_batches(audio: np.ndarray, steps: int, step: int) -> Iterator[np.ndarray]:
    """Batches of 2 s clips at 32 kHz, clip ``k`` centred on the middle of step ``k`` (``step`` samples each).

    Each batch upsamples only its own stretch of the audio (plus the filter's reach), so a
    whole film is never held at 32 kHz.
    """
    lead = _WINDOW // 2 - step // 2  # samples of a clip before its step starts
    reach = _TAPS  # 16 kHz samples the half-band filter needs either side
    for first in range(0, steps, _BATCH):
        count = min(_BATCH, steps - first)
        begin = first * step - lead  # at 32 kHz, may be negative
        span = (count - 1) * step + _WINDOW
        low = begin // 2 - reach
        piece = _slice_padded(audio, low, span // 2 + 2 * reach)
        skip = 2 * reach
        stop = skip + span
        wide = _upsample(piece)[skip:stop]
        yield np.stack([_clip(wide, k * step) for k in range(count)])


def _clip(wide: np.ndarray, start: int) -> np.ndarray:
    stop = start + _WINDOW
    return wide[start:stop]


def _slice_padded(audio: np.ndarray, start: int, length: int) -> np.ndarray:
    """``audio[start:start + length]`` with silence where that runs past either end."""
    out = np.zeros(length, dtype=np.float32)
    low, high = max(start, 0), min(start + length, len(audio))
    if high > low:
        first, last = low - start, high - start
        out[first:last] = audio[low:high]
    return out


def _upsample(audio: np.ndarray) -> np.ndarray:
    """16 kHz to 32 kHz: a zero between every two samples, then the half-band low-pass."""
    wide = np.zeros(2 * len(audio), dtype=np.float32)
    wide[::2] = audio
    return np.convolve(wide, _HALF_BAND, mode="same")


def _clip_tags(weights: dict, clips: np.ndarray) -> np.ndarray:
    probabilities = _forward(weights, clips)
    return np.stack([probabilities[:, _SPEECH], probabilities[:, _SINGING].max(axis=1)], axis=1)


def _clip_tags_with_music(weights: dict, clips: np.ndarray) -> np.ndarray:
    probabilities = _forward(weights, clips)
    return np.stack([probabilities[:, _SPEECH], probabilities[:, _SINGING].max(axis=1), probabilities[:, _MUSIC]], axis=1)


#: tags(music=...) -> (the per-batch reader, its column count).
_PICKS = {False: (_clip_tags, 2), True: (_clip_tags_with_music, 3)}


# --- the model ----------------------------------------------------------------------------


def _forward(weights: dict, clips: np.ndarray) -> np.ndarray:
    """``(clips, 527)`` AudioSet probabilities for ``(clips, samples)`` of 32 kHz audio."""
    return np.concatenate([_forward_few(weights, few) for few in np.split(clips, range(_PASS, len(clips), _PASS))])


def _forward_few(weights: dict, clips: np.ndarray) -> np.ndarray:
    x = _normalised(weights, "bn0", _logmel(weights, clips))[..., None]  # (clips, frames, mel, 1)
    x = _relu6(_normalised(weights, "features.0.2", _pool(_conv3x3(x, weights["features.0.0.weight"]), 2)))
    index = 1
    for expand, blocks, stride in _STAGES:
        for block in range(blocks):
            x = _inverted_residual(weights, f"features.{index}.conv", x, (expand, stride if block == 0 else 1))
            index += 1
    x = _relu6(_normalised(weights, f"features.{index}.1", _conv1x1(x, weights[f"features.{index}.0.weight"])))
    x = x.mean(axis=2)  # over mel: (clips, frames, 1280)
    x = x.max(axis=1) + x.mean(axis=1)
    x = np.maximum(x @ weights["fc1.weight"].T + weights["fc1.bias"], 0.0)
    return 1.0 / (1.0 + np.exp(-(x @ weights["fc_audioset.weight"].T + weights["fc_audioset.bias"])))


def _logmel(weights: dict, clips: np.ndarray) -> np.ndarray:
    """``(clips, frames, 64)``: power spectrogram (Hann, centred, reflect-padded), mel bank, 10 log10."""
    padded = np.pad(clips, ((0, 0), (_N_FFT // 2, _N_FFT // 2)), mode="reflect")
    frames = 1 + (padded.shape[1] - _N_FFT) // _HOP
    index = np.arange(_N_FFT)[None, :] + _HOP * np.arange(frames)[:, None]
    power = np.abs(np.fft.rfft(padded[:, index] * _HANN, axis=-1)) ** 2
    mel = power.astype(np.float32) @ weights["logmel_extractor.melW"]
    return 10.0 * np.log10(np.clip(mel, 1e-10, None))


def _inverted_residual(weights: dict, name: str, x: np.ndarray, shape: tuple) -> np.ndarray:
    """(1x1 expand) -> 3x3 depthwise -> pool -> 1x1 project, plus the input where the shape is unchanged."""
    expand, stride = shape
    y, at = x, 0
    if expand != 1:
        y = _relu6(_normalised(weights, f"{name}.1", _conv1x1(y, weights[f"{name}.0.weight"])))
        at = 3
    y = _relu6(_normalised(weights, f"{name}.{at + 2}", _pool(_conv3x3(y, weights[f"{name}.{at}.weight"]), stride)))
    y = _normalised(weights, f"{name}.{at + 5}", _conv1x1(y, weights[f"{name}.{at + 4}.weight"]))
    return x + y if stride == 1 and x.shape[-1] == y.shape[-1] else y


def _normalised(weights: dict, name: str, x: np.ndarray) -> np.ndarray:
    """Batch normalisation with the stored statistics, on the last axis."""
    scale = weights[f"{name}.weight"] / np.sqrt(weights[f"{name}.running_var"] + 1e-5)
    return x * scale + (weights[f"{name}.bias"] - weights[f"{name}.running_mean"] * scale)


def _relu6(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 6.0)


def _pool(x: np.ndarray, stride: int) -> np.ndarray:
    """Average pooling over ``stride`` x ``stride`` of (clips, H, W, C); an odd last row or column is dropped."""
    if stride == 1:
        return x
    clips, height, width, channels = x.shape
    rows, columns = height // stride, width // stride
    used_rows, used_columns = rows * stride, columns * stride
    return x[:, :used_rows, :used_columns].reshape(clips, rows, stride, columns, stride, channels).mean(axis=(2, 4))


def _conv3x3(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """3x3 convolution, zero-padded, of ``(C, 1, 3, 3)`` kernels: depthwise, or one input channel into C."""
    clips, height, width = x.shape[:3]
    channels = kernel.shape[0]
    padded = np.zeros((clips, height + 2, width + 2, channels), dtype=np.float32)
    padded[:, 1:-1, 1:-1] = x
    # Width and channels as one long axis: numpy is several times slower over many short ones.
    lines = padded.reshape((clips, height + 2, -1))
    out = np.zeros((clips, height, width * channels), dtype=np.float32)
    for row in range(3):
        for column in range(3):
            below, first = row + height, column * channels
            last = first + width * channels
            out += lines[:, row:below, first:last] * np.tile(kernel[:, 0, row, column], width)
    return out.reshape((clips, height, width, channels))


def _conv1x1(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """1x1 convolution of ``(C_out, C_in, 1, 1)`` kernels on the last axis."""
    return (x.reshape(-1, x.shape[-1]) @ kernel[:, :, 0, 0].T).reshape(x.shape[:-1] + (kernel.shape[0],))
