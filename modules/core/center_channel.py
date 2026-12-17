"""Decode only the centre channel of a surround track, where film mixes put the dialogue.

On three 5.1 titles (CPU, 2026-12-15) decoding the centre channel (FC) instead of the mono
downmix cut deletions by 21% and kept 12 more spoken lines; on the Arc A380 with turbo it
lowered WER from 0.133 to 0.118 for 13% more time. The downmix mixes the music and effects of
the other channels back over the dialogue.

Only a layout that carries FC and at least two other channels is used this way: 3.0 and up,
5.1, 7.1, and the bed an Atmos stream (TrueHD, E-AC-3 JOC) decodes to. Stereo has no FC, and
``pan=mono|c0=FC`` on it produces silence with no error, so stereo, mono, an unknown layout and
a probe that fails all keep the downmix. Raw PCM uploads (Bazarr's default ``encode=false``)
are mono already and are never probed; Bazarr with "Pass video filename" sends ``video_file``,
which the server decodes from the source, so it applies there.

``CENTER_CHANNEL=false`` turns it off.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

from modules.core import process_exec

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
    """The centre-channel pan filter when the stream to decode is surround with a centre, else None.

    ``stereo`` gives the two-channel form, for vocal isolation's input.
    """
    layout = _centre_layout(source_path, input_flags, stream_index)
    if layout is None:
        return None
    logger.info("[Audio] %s audio: using the centre channel, where the dialogue is.", layout)
    return PAN_FILTER_STEREO if stereo else PAN_FILTER


def _centre_layout(source_path: str, input_flags: Optional[list], stream_index: Optional[int]) -> Optional[str]:
    """The stream's layout when it qualifies (the setting on, not raw PCM, a centre and more), else None."""
    if not enabled() or input_flags:
        return None
    layout = _stream_layout(source_path, stream_index)
    return layout if layout and has_centre(layout) else None


def has_centre(layout: str) -> bool:
    """Whether ``layout`` (an ffmpeg layout name) has FC and at least two other channels."""
    channels = _layouts().get(str(layout).strip().lower())
    return bool(channels) and "FC" in channels and len(channels) >= 3


def _stream_layout(source_path: str, stream_index: Optional[int]) -> Optional[str]:
    """The channel layout of the stream ffmpeg will decode: ``stream_index``, or the first audio stream."""
    selector = str(stream_index) if stream_index is not None else "a:0"
    lines = _run(
        ["ffprobe", "-v", "error", "-select_streams", selector, "-show_entries", "stream=channel_layout", "-of", "csv=p=0", source_path]
    )
    return lines[0].strip() if lines else None


@functools.lru_cache(maxsize=1)
def _layouts() -> dict[str, tuple[str, ...]]:
    """ffmpeg's standard layouts, name -> channels, read once from ``ffmpeg -layouts``."""
    lines = _run(["ffmpeg", "-hide_banner", "-layouts"])
    start = _table_start(lines)
    rows = [line.split() for line in lines[start:]]
    return {parts[0].lower(): tuple(parts[1].split("+")) for parts in rows if len(parts) == 2}


def _table_start(lines: list[str]) -> int:
    """The first row after the "Standard channel layouts" heading and its column titles."""
    for index, line in enumerate(lines):
        if line.startswith("Standard channel layouts"):
            return index + 2
    return len(lines)


def _run(command: list[str]) -> list[str]:
    """The command's stdout lines, or [] when it fails or can't run."""
    try:
        result = process_exec.run_capture(command, timeout=_PROBE_TIMEOUT_SEC)
    except (OSError, RuntimeError) as exc:
        logger.debug("[Audio] %s failed: %s", command[0], exc)
        return []
    return (result.stdout or "").strip().splitlines() if result.returncode == 0 else []
