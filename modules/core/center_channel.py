"""Decode only the centre channel of a surround track, where film mixes put the dialogue.

On three 5.1 titles (CPU, 2026-12-15) decoding the centre channel (FC) instead of the mono
downmix cut deletions by 21% and kept 12 more spoken lines; on the Arc A380 with turbo it
lowered WER from 0.133 to 0.118 for 13% more time. The downmix mixes the music and effects of
the other channels back over the dialogue.

Only a layout that carries FC and at least two other channels is used this way: 3.0 and up,
5.1, 7.1, and the bed an Atmos stream (TrueHD, E-AC-3 JOC) decodes to. Stereo has no FC, and
``pan=mono|c0=FC`` on it produces silence with no error, so stereo, mono, an unknown layout and
a film ffprobe can't read all keep the downmix. A folder that fails ends the job (source_read).
Raw PCM uploads (Bazarr's default ``encode=false``) are mono already and are never probed; Bazarr
with "Pass video filename" sends ``video_file``, which the server decodes from the source, so it
applies there.

Some concerts have next to nothing in the centre. :func:`_centre_is_empty` finds them, and they
keep the downmix too.

``CENTER_CHANNEL=false`` turns it off.
"""

from __future__ import annotations

import logging
import math
import os
import re
from typing import Optional

from modules.core import process_exec, source_read

logger = logging.getLogger(__name__)

#: The filters that keep only the front-centre channel: mono for the decoder's 16 kHz input, and
#: the same channel on both sides for vocal isolation's stereo input.
PAN_FILTER = "pan=mono|c0=FC"
PAN_FILTER_STEREO = "pan=stereo|c0=FC|c1=FC"
_PROBE_TIMEOUT_SEC = 30


def enabled() -> bool:
    """Whether surround tracks are decoded from their centre channel (``CENTER_CHANNEL``, default on)."""
    return str(os.environ.get("CENTER_CHANNEL", "true")).strip().lower() not in ("false", "0", "no", "off")


def filter_for(
    source_path: str, input_flags: Optional[list] = None, stream_index: Optional[int] = None, *, stereo: bool = False
) -> Optional[str]:
    """The centre-channel pan filter when the stream to decode is surround with a centre, else None."""
    return plan(source_path, input_flags, stream_index, stereo=stereo)[0]


def plan(
    source_path: str, input_flags: Optional[list] = None, stream_index: Optional[int] = None, *, stereo: bool = False
) -> tuple[Optional[str], Optional[int]]:
    """``(pan filter, stream to map)`` for this decode, or ``(None, stream_index)`` to leave it as it is.

    With no ``stream_index``, the stream is the one ffmpeg picks by itself (:func:`_default_stream`),
    and it is returned so the caller maps it explicitly: the stream probed is then the stream decoded.
    ``stereo`` gives the two-channel pan, for vocal isolation's input.
    """
    index, layout = _qualifying_stream(source_path, input_flags, stream_index)
    if layout is None:
        return None, stream_index
    if _centre_is_empty(source_path, index, layout):
        logger.info("[Audio] %s audio with an empty centre channel: using the downmix.", layout)
        return None, stream_index
    logger.info("[Audio] %s audio: using the centre channel, where the dialogue is.", layout)
    return (PAN_FILTER_STEREO if stereo else PAN_FILTER), index


def _qualifying_stream(source_path: str, input_flags: Optional[list], stream_index: Optional[int]) -> tuple[Optional[int], Optional[str]]:
    """``(index, layout)`` when the setting is on, the source isn't raw PCM, and the stream has a centre and more."""
    if not enabled() or input_flags:
        return None, None
    index, layout = _stream_to_decode(source_path, stream_index)
    return (index, layout) if layout and has_centre(layout) else (None, None)


#: The centre is compared with the front left and right in 12 windows of 10 s spread over the file.
_WINDOWS, _WINDOW_SEC = 12, 10
#: Empty is this far (dB) under the louder front, where that front is above the quiet level.
_EMPTY_GAP_DB, _QUIET_DB = 20.0, -60.0
#: A shorter source is a clip, and a clip of a scene with only music looks like a mix without a centre.
_MIN_CHECK_SEC = 600.0
_RMS = re.compile(r"RMS level dB: (\S+)")


def _centre_is_empty(source_path: str, index: Optional[int], layout: str) -> bool:
    """Whether the centre carries next to nothing in more than half of the file, as in some concerts.

    It stops once half of the windows have a live centre, which takes six short reads for most films. A window
    that can't be read counts as live.
    """
    duration = _duration(source_path)
    if duration < _MIN_CHECK_SEC:
        return False
    live = 0
    for window in range(_WINDOWS):
        live += not _window_is_empty(source_path, index, layout, duration * (window + 0.5) / _WINDOWS)
        if live >= _WINDOWS / 2:
            return False
    return True


def _window_is_empty(source_path: str, index: Optional[int], layout: str, start: float) -> bool:
    """Whether the fronts are heard in this window and the centre is far under them."""
    command = ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.1f}", "-t", str(_WINDOW_SEC), "-i", source_path]
    command += ["-map", f"0:{index}", "-af", "astats=measure_perchannel=RMS_level:measure_overall=none", "-f", "null", "-"]
    lines = _run(command, "stderr", source_path=source_path)
    levels = dict(zip(_layouts()[layout.strip().lower()], map(float, _RMS.findall("\n".join(lines)))))
    front = max(levels.get("FL", -math.inf), levels.get("FR", -math.inf))
    return front > _QUIET_DB and levels.get("FC", front) < front - _EMPTY_GAP_DB


def has_centre(layout: str) -> bool:
    """Whether ``layout`` (an ffmpeg layout name) has FC and at least two other channels."""
    channels = _layouts().get(str(layout).strip().lower())
    return bool(channels) and "FC" in channels and len(channels) >= 3


#: One row per audio stream: index, channels, channel layout, default disposition.
_PROBE = "ffprobe -v error -select_streams a -show_entries stream=index,channels,channel_layout:stream_disposition=default -of csv=p=0"


def _stream_to_decode(source_path: str, stream_index: Optional[int]) -> tuple[Optional[int], Optional[str]]:
    """``(index, channel layout)`` of the audio stream ffmpeg decodes: ``stream_index``, or its own pick."""
    chosen = _pick(_audio_streams(source_path), stream_index)
    return (chosen[0], chosen[3]) if chosen else (None, None)


def _audio_streams(source_path: str) -> list:
    """The source's audio streams as ``(index, channels, default, layout)`` rows."""
    rows = (_stream_row(line) for line in _run([*_PROBE.split(), source_path], source_path=source_path))
    return [row for row in rows if row is not None]


def _pick(streams: list, stream_index: Optional[int]) -> Optional[tuple]:
    """The mapped stream, or ffmpeg's own pick when nothing is mapped."""
    if stream_index is None:
        return _default_stream(streams)
    return next((row for row in streams if row[0] == stream_index), None)


def _stream_row(line: str) -> Optional[tuple[int, int, int, str]]:
    """``(index, channels, default, layout)`` from one ffprobe csv row, or None."""
    parts = [part.strip() for part in line.split(",")]
    try:
        index, channels = int(parts[0]), int(parts[1])
        layout, default = parts[2], int(parts[3]) if len(parts) > 3 else 0
    except (IndexError, ValueError):
        return None
    return index, channels, default, layout


def _default_stream(streams: list) -> Optional[tuple]:
    """ffmpeg's own choice with no ``-map``: a default-disposition stream first, then the most channels, then the first."""
    if not streams:
        return None
    return max(streams, key=lambda row: (row[2], row[1], -row[0]))


#: ffmpeg's standard layouts once read; empty until a read succeeds.
_LAYOUTS: dict[str, tuple[str, ...]] = {}


def _layouts() -> dict[str, tuple[str, ...]]:
    """ffmpeg's standard layouts, name -> channels, from ``ffmpeg -layouts``.

    Kept once read. A read that fails (a timeout, an error) isn't kept, so the next call tries
    again instead of skipping the centre channel until a restart.
    """
    if not _LAYOUTS:
        lines = _run(["ffmpeg", "-hide_banner", "-layouts"])
        start = _table_start(lines)
        rows = [line.split() for line in lines[start:]]
        _LAYOUTS.update({parts[0].lower(): tuple(parts[1].split("+")) for parts in rows if len(parts) == 2})
    return _LAYOUTS


def _table_start(lines: list[str]) -> int:
    """The first row after the "Standard channel layouts" heading and its column titles."""
    for index, line in enumerate(lines):
        if line.startswith("Standard channel layouts"):
            return index + 2
    return len(lines)


def _duration(source_path: str) -> float:
    """The source's length in seconds, 0 when it isn't known."""
    lines = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", source_path], source_path=source_path)
    try:
        return float(lines[0])
    except (IndexError, ValueError):
        return 0.0


def _run(command: list[str], stream: str = "stdout", *, source_path: Optional[str] = None) -> list[str]:
    """The lines of the command's stdout (or stderr), or [] when it fails or can't run.

    With ``source_path``, the film it reads, a folder that fails raises SourceReadError.
    """

    def run() -> process_exec.CommandResult:
        result = process_exec.run_capture(command, timeout=_PROBE_TIMEOUT_SEC, check=True)
        for line in result.stderr.splitlines():
            source_read.stop_on_read_error(line)  # a window that breaks off
        return result

    try:
        result = source_read.look(run, source_path) if source_path else run()
    except source_read.SourceReadError:
        raise
    except (OSError, RuntimeError) as exc:
        logger.debug("[Audio] %s failed: %s", command[0], exc)
        return []
    return (getattr(result, stream) or "").strip().splitlines()
