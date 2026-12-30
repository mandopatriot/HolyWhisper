"""Prepares a film's sound for FASTER-WHISPER in pieces, with the same result as in one go.

faster-whisper turns all the sound of a call into a mel spectrogram before the first line. On the way it holds the film several
times over, as overlapping windows and as their spectrum: 50 minutes took 3 GB for a moment, at the film's start and again each
time it went on after a language question. In pieces only the finished spectrogram grows with the film, 184 MB for each hour with
large-v3.

The loudest value of the whole film sets the floor for all of them, so that step comes last, over all pieces. The library has an
open proposal for the same idea (SYSTRAN/faster-whisper, pull request 1730). This file goes when a release has it.
"""

from __future__ import annotations

import functools
import itertools
import logging
import sys
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Frames of 10 ms prepared at a time, about 20 s. The last piece takes what's left as well: numpy multiplies a single frame in
#: another way, which can change its last digit.
PIECE_FRAMES = 2048


def in_pieces(library_model: Any) -> None:
    """Have the extractor that faster-whisper's model class uses work in pieces. On the class, and once."""
    extractor = getattr(sys.modules.get(library_model.__module__), "FeatureExtractor", None)
    if extractor is None:
        logger.warning(
            "[FasterWhisper] This version of faster-whisper prepares its sound in a place the server doesn't know. Films are prepared "
            "in one go, and a long one needs a lot of memory for a moment."
        )
        return
    if hasattr(extractor.__call__, "__wrapped__"):
        return
    whole = extractor.__call__

    @functools.wraps(whole)
    def _call(self: Any, waveform: np.ndarray, padding: int = 160, chunk_length: int | None = None) -> np.ndarray:
        if waveform.ndim != 1 or len(waveform) + padding <= self.n_fft:  # the few samples of a sound this short are mirrored more than once
            return whole(self, waveform, padding=padding, chunk_length=chunk_length)
        if chunk_length is not None:
            self.n_samples = chunk_length * self.sampling_rate
            self.nb_max_frames = self.n_samples // self.hop_length
        return _spectrogram(self, waveform, len(waveform) + padding)

    extractor.__call__ = _call


def _spectrogram(extractor: Any, waveform: np.ndarray, length: int) -> np.ndarray:
    """The log-mel spectrogram of ``waveform`` with silence behind it up to ``length`` samples."""
    window = np.hanning(extractor.n_fft + 1)[:-1].astype(np.float32)
    done = np.empty((len(extractor.mel_filters), length // extractor.hop_length), np.float32)
    count = done.shape[1]
    for first, last in itertools.pairwise([*range(0, max(count - PIECE_FRAMES, 1), PIECE_FRAMES), count]):
        piece = done[:, first:last]
        start = first * extractor.hop_length - extractor.n_fft // 2
        sound = _sound(waveform, length, start, start + (last - first - 1) * extractor.hop_length + extractor.n_fft)
        frames = np.lib.stride_tricks.sliding_window_view(sound, extractor.n_fft)[:: extractor.hop_length]
        spectrum = np.fft.rfft(frames * window, axis=-1).astype(np.complex64, copy=False)
        piece[:] = np.log10(np.maximum(extractor.mel_filters @ np.abs(spectrum.T) ** 2, 1e-10))
    np.maximum(done, done.max() - 8.0, out=done)
    done += 4.0
    done /= 4.0
    return done


def _sound(waveform: np.ndarray, length: int, start: int, stop: int) -> np.ndarray:
    """The samples from ``start`` to ``stop``. Before the first and behind the last of ``length`` the sound is mirrored."""
    at = np.abs(np.arange(start, stop))
    at = np.where(at < length, at, 2 * (length - 1) - at)
    heard = at < len(waveform)
    return np.where(heard, waveform[np.where(heard, at, 0)], 0.0).astype(np.float32)
