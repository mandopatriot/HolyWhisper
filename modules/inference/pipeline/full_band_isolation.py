"""Feed vocal isolation the request's full-band audio rather than its 16 kHz mono WAV.

Every request is first standardized to a 16 kHz mono WAV for the decoder, and isolation
used to upsample that file to 44.1 kHz stereo. UVR-MDX-NET-Inst_HQ_3 separates much
better from the real full-band, stereo signal: on the first 10 minutes of a series episode
its dialogue-to-rest energy ratio went from +6.2 dB to +13.5 dB, and WER from 0.164 to
0.100. When the request has original media (a mapped ``video_file``/``local_path``, or an
uploaded container such as the whisper-subtitles plugin's ``.mka``), isolation reads it,
with the same stream and delay correction the 16 kHz WAV got. Raw-PCM uploads (Bazarr's
``encode=false``) carry nothing more and keep the old path.
"""

import contextvars
import logging
import os

from modules.core import config_uvr, utils

logger = logging.getLogger(__name__)

#: This request's original media for isolation: path, stream index and delay filter.
_SOURCE: contextvars.ContextVar[dict | None] = contextvars.ContextVar("uvr_full_band_source", default=None)


def remember_source(source_path, input_flags, stream_index=None, delay_filter=None) -> None:
    """Record the request's original media for isolation, or nothing for raw PCM."""
    _SOURCE.set(None)
    if not config_uvr.UVR_FULL_BAND or input_flags or not source_path:
        return
    _SOURCE.set({"path": source_path, "stream_index": stream_index, "delay_filter": delay_filter})


def forget_source() -> None:
    """Drop any recorded source, so a pooled thread can't reuse another request's."""
    _SOURCE.set(None)


def remembered_source() -> dict | None:
    """The original media recorded for this request, if any."""
    return _SOURCE.get()


def input_bytes(seconds: float) -> int:
    """The room so much of :func:`isolation_input` needs: 44.1 kHz stereo from the original media, else 16 kHz mono."""
    return int(seconds * (32_000 if _SOURCE.get() is None else 176_400))


def isolation_input(audio_path: str) -> str:
    """The file isolation should read: the full-band preparation, else ``audio_path``."""
    source = _SOURCE.get()
    if source is None or not os.path.exists(source["path"]):
        return audio_path
    try:
        prepared = utils.prepare_full_band_for_uvr(
            source["path"],
            stream_index=source["stream_index"],
            delay_filter=source["delay_filter"],
        )
    except (OSError, RuntimeError, ValueError) as exc:  # FFmpeg failures already come back as None
        logger.warning("[UVR] Full-band preparation raised %s: %s", type(exc).__name__, exc)
        prepared = None
    if not prepared:
        name = os.path.basename(source["path"])
        logger.warning("[UVR] Full-band preparation failed for %s; isolating the 16 kHz mono audio instead", name)
        return audio_path
    logger.info("[UVR] Isolating from the full-band source %s (44.1 kHz stereo)", os.path.basename(source["path"]))
    return prepared


def finish(isolation_in: str, audio_path: str, result_path: str) -> str:
    """The path to decode after isolation, with the full-band input removed.

    A failed isolation hands its input back; that would be the 44.1 kHz preparation, so the
    request's own 16 kHz WAV is decoded instead.
    """
    if isolation_in == audio_path:
        return result_path
    if result_path == isolation_in:
        result_path = audio_path
    utils.secure_remove(isolation_in)
    return result_path


def isolate_from_best_input(audio_path: str, unit_id, run_isolation) -> str:
    """Run ``run_isolation(path, unit_id, force=True)`` on the best input; return the path to decode."""
    isolation_in = isolation_input(audio_path)
    return finish(isolation_in, audio_path, run_isolation(isolation_in, unit_id, force=True))
