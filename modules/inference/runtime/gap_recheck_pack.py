"""Pack the gap re-check's candidates into clips of up to 30 s, and map decoded segments back.

A short clip still costs Whisper a full 30 s encoder pass, so decoding each gap alone would cost
an encoder pass per gap. Instead the gaps (with their context pad) are joined by half a second of
silence into clips of up to 30 s, each decoded once; a segment goes back to the gap whose piece
holds its midpoint, shifted to the file's time. A gap longer than a clip is split across clips.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import wave

import numpy as np

RATE = 16000
MAX_CLIP_SEC = 30.0
JOIN_SEC = 0.5


@dataclasses.dataclass(frozen=True)
class Piece:
    """One stretch of the file in a clip: candidate ``index``, file span ``start``-``end``, placed at ``at`` in the clip."""

    index: int
    start: float
    end: float
    at: float

    @property
    def length(self) -> float:
        """Seconds of audio in the piece."""
        return self.end - self.start


def plan(spans: list, pad: float, duration: float) -> list:
    """Clips (lists of :class:`Piece`) for the candidate ``spans`` (``(start, end)`` in the file), in order."""
    clips: list = [[]]
    for index, (start, end) in enumerate(spans):
        for part in _parts(max(0.0, start - pad), min(duration, end + pad)):
            _place(clips, index, part)
    return [clip for clip in clips if clip]


def _place(clips: list, index: int, part: tuple) -> None:
    """Put one stretch at the end of the last clip, or start a new clip when it wouldn't fit."""
    current = clips[-1]
    at = current[-1].at + current[-1].length + JOIN_SEC if current else 0.0
    if current and at + part[1] - part[0] > MAX_CLIP_SEC:
        current, at = [], 0.0
        clips.append(current)
    current.append(Piece(index, part[0], part[1], at))


def _parts(start: float, end: float) -> list:
    """``start``-``end`` cut into stretches no longer than a clip. Nothing for an empty or reversed span."""
    if end <= start:
        return []
    count = math.ceil((end - start) / MAX_CLIP_SEC)
    step = (end - start) / count
    return [(start + k * step, start + (k + 1) * step) for k in range(count)]


def samples(clip: list, audio: np.ndarray) -> np.ndarray:
    """The clip's audio: each piece's samples at its place, silence between."""
    out = np.zeros(int(math.ceil((clip[-1].at + clip[-1].length) * RATE)), dtype=np.float32)
    for piece in clip:
        first, last = int(piece.start * RATE), int(piece.end * RATE)
        source = np.asarray(audio[first:last], dtype=np.float32)
        begin = int(piece.at * RATE)
        stop = begin + min(len(out) - begin, len(source))
        count = stop - begin
        out[begin:stop] = source[:count]
    return out


def write_wav(path: str, audio: np.ndarray) -> None:
    """16 kHz mono 16-bit PCM, the format the engines decode from a path."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with contextlib.closing(wave.Wave_write(path)) as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.tobytes())


def to_file_time(segment: dict, clip: list):
    """``(candidate index, segment in file time)``, or None when its midpoint falls in a join's silence."""
    piece = _piece_at(clip, (float(segment["start"]) + float(segment["end"])) / 2.0)
    if piece is None:
        return None
    shift = piece.start - piece.at
    moved = dict(segment)
    moved["start"] = round(max(piece.start, float(segment["start"]) + shift), 2)
    moved["end"] = round(min(piece.end, float(segment["end"]) + shift), 2)
    if segment.get("words"):
        # A word whose own midpoint lies outside this piece (in a join, or the next piece) is left out
        # rather than given a time it doesn't have.
        moved["words"] = [_word_in_file_time(word, shift, piece) for word in segment["words"] if _piece_at(clip, _middle(word)) is piece]
    return piece.index, moved


def _middle(item: dict) -> float:
    return (float(item["start"]) + float(item["end"])) / 2.0


def _piece_at(clip: list, moment: float):
    """The piece holding clip time ``moment``, or None in a join's silence."""
    for piece in clip:
        if piece.at <= moment < piece.at + piece.length:
            return piece
    return None


def _word_in_file_time(word: dict, shift: float, piece: Piece) -> dict:
    moved = dict(word)
    moved["start"] = round(min(max(piece.start, float(word["start"]) + shift), piece.end), 2)
    moved["end"] = round(min(max(piece.start, float(word["end"]) + shift), piece.end), 2)
    return moved


def clipped(segments: list, span: tuple) -> list:
    """``segments`` (and their words) clipped to ``span``, the gap they were kept for; any left empty drop out."""
    out = []
    for segment in segments:
        moved = dict(segment, start=max(span[0], float(segment["start"])), end=min(span[1], float(segment["end"])))
        if segment.get("words"):
            moved["words"] = [_word_within(word, span) for word in segment["words"]]
        if moved["end"] > moved["start"]:
            out.append(moved)
    return out


def _word_within(word: dict, span: tuple) -> dict:
    return dict(word, start=min(max(span[0], float(word["start"])), span[1]), end=min(max(span[0], float(word["end"])), span[1]))
