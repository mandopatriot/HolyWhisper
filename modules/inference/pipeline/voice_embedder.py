"""A speaker embedding for each segment's voice, taken from the vocal stem.

The sung-lines rule (``sung_rule``) asks whose voice a sung run is in. The voice comes from
the isolated vocals: with music under most lines of a musical, embeddings from the plain mix
dropped the rule's accuracy on Encanto from 96% to 70%.

The model is WeSpeaker's ResNet34 trained on VoxCeleb (Apache-2.0, ONNX, 26 MB,
huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM), run on the CPU. Its input is
Kaldi's log mel filterbank, written out here in numpy (25 ms frames every 10 ms, DC offset
removed, pre-emphasis 0.97, Povey window, 80 mel bins from 20 Hz to 8 kHz, mean-normalised
over the utterance); it matches kaldi-native-fbank to 5e-4.

Only the segment's voiced part is embedded: the 25 ms frames of the stem above -45 dBFS,
from 0.3 s before the segment to 0.3 s after, up to 10 s. A segment with less than a second
of them has no usable voice and gets a row of NaN.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Optional, Sequence

import numpy as np

DIMENSIONS = 256
_RATE = 16000
_FRAME, _SHIFT, _N_FFT, _BINS = 400, 160, 512, 80
_PAD_SEC, _MIN_VOICED_SEC, _MAX_VOICED_SEC = 0.3, 1.0, 10.0
_VOICED_DBFS = -45.0
_PAUSE_EVERY = 50
_POVEY = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_FRAME) / (_FRAME - 1))) ** 0.85
_FLOOR = 1.1920929e-07  # float32 epsilon, Kaldi's floor under the log


def open_session(path: str) -> Any:
    """An ONNX Runtime session for the speaker model, on the CPU."""
    runtime = importlib.import_module("onnxruntime")
    return runtime.InferenceSession(path, providers=["CPUExecutionProvider"])


def embed(stem: np.ndarray, segments: Sequence[Any], session: Any, pause: Optional[Callable[[], Any]] = None) -> np.ndarray:
    """``(n, 256)`` unit voice embeddings from 16 kHz mono ``stem``; NaN rows where a segment has no usable voice.

    ``pause`` is called every 50 segments, so a film's worth of embeddings can yield to a
    priority request.
    """
    out = np.full((len(segments), DIMENSIONS), np.nan, dtype=np.float64)
    for k, segment in enumerate(segments):
        start = float(segment.get("start") or 0.0)
        voice = voiced(stem, start, float(segment.get("end") or start))
        if len(voice) >= _MIN_VOICED_SEC * _RATE:
            out[k] = _embedding(session, voice)
        _pause_after(pause, k)
    return out


def _pause_after(pause: Optional[Callable[[], Any]], index: int) -> None:
    if pause is not None and index % _PAUSE_EVERY == _PAUSE_EVERY - 1:
        pause()


def voiced(stem: np.ndarray, start: float, end: float) -> np.ndarray:
    """The stem's samples around ``[start, end]`` whose 25 ms frame is above -45 dBFS, at most 10 s."""
    first = max(0, int((start - _PAD_SEC) * _RATE))
    last = min(len(stem), int((end + _PAD_SEC) * _RATE))
    count = max(0, last - first) // _FRAME
    stop = first + count * _FRAME
    frames = np.asarray(stem[first:stop], dtype=np.float32).reshape(count, _FRAME)
    level = 20.0 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-9) if count else np.zeros(0)
    return frames[level > _VOICED_DBFS].reshape(-1)[: int(_MAX_VOICED_SEC * _RATE)]


def _embedding(session: Any, voice: np.ndarray) -> np.ndarray:
    features = fbank(voice)
    features = features - features.mean(axis=0, keepdims=True)
    vector = np.asarray(session.run(None, {"feats": features[None].astype(np.float32)})[0][0], dtype=np.float64)
    return vector / (np.linalg.norm(vector) + 1e-9)


def fbank(wave: np.ndarray) -> np.ndarray:
    """``(frames, 80)`` Kaldi log mel filterbank energies of 16 kHz samples in [-1, 1]."""
    wave = np.asarray(wave, dtype=np.float64) * 32768.0
    count = 1 + (len(wave) - _FRAME) // _SHIFT if len(wave) >= _FRAME else 0
    if count == 0:
        return np.zeros((0, _BINS), dtype=np.float32)
    frames = wave[np.arange(_FRAME)[None, :] + _SHIFT * np.arange(count)[:, None]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1] * (1.0 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
    power = np.abs(np.fft.rfft(frames * _POVEY, _N_FFT, axis=1)) ** 2
    return np.log(np.maximum(power @ _MEL_BANK.T, _FLOOR)).astype(np.float32)


def _mel(hertz: Any) -> Any:
    return 1127.0 * np.log(1.0 + hertz / 700.0)


def _mel_bank() -> np.ndarray:
    """``(80, 257)``: Kaldi's triangular filters, evenly spaced in mel from 20 Hz to 8 kHz."""
    low, high = _mel(20.0), _mel(_RATE / 2.0)
    width = (high - low) / (_BINS + 1)
    mel = _mel(np.arange(_N_FFT // 2) * (_RATE / _N_FFT))
    bank = np.zeros((_BINS, _N_FFT // 2 + 1))
    for index in range(_BINS):
        left, centre, right = low + index * width, low + (index + 1) * width, low + (index + 2) * width
        rising, falling = (mel - left) / (centre - left), (right - mel) / (right - centre)
        bank[index, : _N_FFT // 2] = np.where((mel > left) & (mel < right), np.where(mel <= centre, rising, falling), 0.0)
    return bank


_MEL_BANK = _mel_bank()
