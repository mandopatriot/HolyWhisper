"""Looks for the speech in a film without holding its sound in memory, with the same values as faster-whisper's own scan.

faster-whisper reads the whole film, and on the way to its detector it holds it several times over: 1.4 GB for two hours. The server
scans a film too, at its end and after a pause, and there the memory of a small computer ran out. Here the film is read in blocks,
and each goes to the detector as soon as it's full. Only the values stay, one for 32 ms, and faster-whisper's own rules make the
spans of speech out of them.
"""

from __future__ import annotations

import dataclasses
import functools
import gc
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

#: The detector's window, how much of the one before it hears again, and how many go in at once. All as in faster-whisper.
_WINDOW, _CONTEXT, _AT_ONCE = 512, 64, 10000
_STEPS = ("_ignore_invalid_frames", "_group_frames", "_resample_frames")


@dataclasses.dataclass(frozen=True)
class Film:
    """Stands in for the sound in faster-whisper's scan, which asks for its length, a copy with silence behind it, and the values."""

    length: int
    values: Any

    @property
    def shape(self) -> tuple[int]:
        """As an array of samples has it."""
        return (self.length,)

    def __len__(self) -> int:
        return self.length

    def __array_function__(self, function: Any, _types: Any, args: tuple, _more: dict) -> Any:
        return Film(self.length + args[1][1], self.values) if function is np.pad else NotImplemented


class _Unheard:
    """A film on its way to the detector. Its length is known when all of it was read."""

    def __init__(self, blocks: Iterable[np.ndarray]) -> None:
        self._blocks = blocks
        self._length = 0

    def __len__(self) -> int:
        return self._length

    def pieces(self) -> Iterator[np.ndarray]:
        """The sound in full pieces, and what's left with silence up to the next window's end, a whole window at least."""
        full, kept = _AT_ONCE * _WINDOW, np.empty(0, np.int16)
        for block in self._blocks:
            self._length += len(block)
            kept = np.concatenate([kept, block])
            while len(kept) >= full:
                yield _decimals(kept[:full])
                kept = kept[full:]
        last = np.pad(_decimals(kept), (0, _WINDOW - len(kept) % _WINDOW))
        last[-_CONTEXT:] = 0  # faster-whisper does this to the film's last samples as well
        yield last


def hear(detector: Any, reader: Any, path: str) -> Film:
    """The film at ``path`` for faster-whisper's scan. ``detector`` and ``reader`` are its modules ``vad`` and ``audio``."""
    _let_through(detector.SileroVADModel)
    film = _Unheard(_blocks(reader, path))
    values = detector.get_vad_model()(film)
    gc.collect()  # the reader's resampler stays in memory otherwise, says faster-whisper
    if len(film) == 0:
        raise ValueError("there is no sound in it")
    return Film(len(film), values)


def _let_through(model_class: Any) -> None:
    """Have the detector take a film in pieces, and give back the values of one it has heard. On the class, and once."""
    whole = model_class.__call__
    if hasattr(whole, "__wrapped__"):
        return

    @functools.wraps(whole)
    def _call(self: Any, audio: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(audio, Film):
            return audio.values
        return _values(self.session, audio.pieces()) if isinstance(audio, _Unheard) else whole(self, audio, *args, **kwargs)

    model_class.__call__ = _call


def _values(session: Any, pieces: Iterable[np.ndarray]) -> np.ndarray:
    """The detector's values. What it remembers, and the last samples of a piece, go on into the next one."""
    h = c = np.zeros((1, 1, 128), np.float32)
    before, found = np.zeros((1, _CONTEXT), np.float32), []
    for piece in pieces:
        windows = piece.reshape(-1, _WINDOW)
        ends = np.concatenate([before, windows[:, -_CONTEXT:]])
        values, h, c = session.run(None, {"input": np.concatenate([ends[:-1], windows], 1), "h": h, "c": c})
        before = ends[-1:]
        found.append(values)
    return np.concatenate(found)


def _blocks(reader: Any, path: str) -> Iterator[np.ndarray]:
    """The sound at 16 kHz as faster-whisper's ``decode_audio`` reads it, by its own steps."""
    valid, grouped, resampled = (getattr(reader, name) for name in _STEPS)
    resampler = reader.av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    with reader.av.open(path, mode="r", metadata_errors="ignore") as container:
        for frame in resampled(grouped(valid(container.decode(audio=0)), 500000), resampler):
            yield frame.to_ndarray().reshape(-1)


def _decimals(block: np.ndarray) -> np.ndarray:
    return block.astype(np.float32) / 32768.0
