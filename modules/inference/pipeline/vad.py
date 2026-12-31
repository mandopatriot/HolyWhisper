"""
Voice Activity Detection (VAD) via Silero (Unified C++ implementation).

This module provides high-precision speech/silence segmentation using the
Silero VAD model via the optimized faster-whisper backend.
"""

import functools
import logging
import os
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from types import ModuleType
from typing import Any

from modules.core import config, config_paths, process_exec, utils
from modules.inference.pipeline import scan_in_pieces

try:
    import faster_whisper.audio as fw_audio
    import faster_whisper.vad as fw_vad

    FwOpts = fw_vad.VadOptions
    fw_get_ts = fw_vad.get_speech_timestamps
    fw_decode = fw_audio.decode_audio
except ImportError:
    fw_audio, fw_vad, FwOpts, fw_get_ts, fw_decode = None, None, None, None, None

# Lazy-loaded modules for hardware coordination
logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


_VAD_STATE = {"wrapped": False, "wrapped_func": None}

AudioBuffer = Sequence[float]
VadTimestamp = Mapping[str, float | int]
VadTimestampList = list[VadTimestamp] | tuple[VadTimestamp, ...]
VadCallable = Callable[..., VadTimestampList]
DecodeAudioCallable = Callable[..., AudioBuffer]


def reset_vad_state():
    """Reset VAD module state. Intended for use in tests."""
    _VAD_STATE["wrapped"] = False
    _VAD_STATE["wrapped_func"] = None


def lazy_import_vad():
    """Return VAD components and apply monkeypatching for metrics logging."""
    module_obj = sys.modules[__name__]
    if module_obj.fw_get_ts is not None and not _VAD_STATE["wrapped"]:
        wrapped = _build_wrapped_get_speech_timestamps(module_obj.fw_get_ts)
        module_obj.fw_get_ts = wrapped
        _VAD_STATE["wrapped_func"] = wrapped
        _VAD_STATE["wrapped"] = True

    # Always ensure sys.modules is patched if the module is loaded
    _patch_loaded_faster_whisper_modules(_VAD_STATE["wrapped_func"])

    return module_obj.fw_get_ts, FwOpts, fw_decode


def wrap_patched_vad(wrap: Callable[[VadCallable], VadCallable]) -> bool:
    """Put ``wrap(current)`` where this module patches faster-whisper's ``get_speech_timestamps``.

    :func:`lazy_import_vad` re-patches faster-whisper's modules on every call (every decode of a
    file goes through it), so a wrapper set on them directly would be replaced by the next one,
    possibly in the middle of another thread's decode. Wrapping the function it patches with
    keeps both: the metrics log and the caller's wrapper. False when faster-whisper isn't there.
    """
    lazy_import_vad()
    current = _VAD_STATE["wrapped_func"]
    if current is None:
        return False
    _VAD_STATE["wrapped_func"] = wrap(current)
    _patch_loaded_faster_whisper_modules(_VAD_STATE["wrapped_func"])
    return True


def _build_wrapped_get_speech_timestamps(orig_get_ts: VadCallable) -> VadCallable:
    def get_speech_timestamps_wrapped(audio: AudioBuffer, *args: Any, **kwargs: Any) -> VadTimestampList:
        res = orig_get_ts(audio, *args, **kwargs)
        _log_vad_statistics_safe(audio, res)
        return res

    return get_speech_timestamps_wrapped


def _log_vad_statistics_safe(audio: AudioBuffer, res: Any) -> None:
    try:
        if isinstance(res, (list, tuple)):
            _log_vad_statistics(audio, res)
    except _ANY_EXCEPTION as e:
        logger.debug("[VAD] Failed to log VAD statistics: %s", e)


def _log_vad_statistics(audio: AudioBuffer, res: VadTimestampList) -> None:
    total_sec = len(audio) / 16000.0
    speech_sec = sum((ts["end"] - ts["start"]) / 16000.0 for ts in res)
    removed_sec = total_sec - speech_sec
    removed_pct = (removed_sec / total_sec) * 100 if total_sec > 0 else 0.0
    logger.info(
        "[VAD] Speech detection complete: processed %s of audio | VAD removed %s (%.1f%% silence)",
        utils.format_duration(total_sec),
        utils.format_duration(removed_sec),
        removed_pct,
    )


def _patch_loaded_faster_whisper_modules(wrapped_func: VadCallable | None) -> None:
    if wrapped_func is None:
        return
    try:
        # Snapshot (tuple): an import on another thread can grow sys.modules mid-iteration.
        for name, module in tuple(sys.modules.items()):
            if _is_patchable_faster_whisper_module(name, module):
                setattr(module, "get_speech_timestamps", wrapped_func)
    except (RuntimeError, KeyError, AttributeError, TypeError):
        pass


def _is_patchable_faster_whisper_module(name: str, module: ModuleType | object) -> bool:
    return bool(name.startswith("faster_whisper") and module and hasattr(module, "get_speech_timestamps"))


def decode_audio(
    audio_path: str, start_offset: float | None = None, duration: float | None = None, *, for_scan: bool = False
) -> AudioBuffer:
    """
    Optimized audio decoding and 16kHz mono resampling using ffmpeg.
    Supports seeking to specific offsets and limiting duration.
    ``for_scan``: only :func:`get_speech_timestamps` gets it, so the sound needn't be kept (scan_in_pieces).
    """
    _, _, fw_decode_audio = lazy_import_vad()
    if fw_decode_audio is None:
        raise ImportError("faster-whisper audio utilities not found.")
    if for_scan:
        fw_decode_audio = functools.partial(_heard_in_pieces, fw_decode_audio)

    if _should_decode_directly(start_offset, duration):
        return fw_decode_audio(audio_path, sampling_rate=16000)
    return _decode_audio_slice_with_ffmpeg(fw_decode_audio, audio_path, start_offset, duration)


def _heard_in_pieces(fw_decode_audio: DecodeAudioCallable, audio_path: str, sampling_rate: int) -> AudioBuffer:
    """The film as faster-whisper's scan needs it, or its whole sound as before when that fails. A broken film fails there too."""
    try:
        return scan_in_pieces.hear(fw_vad, fw_audio, audio_path)
    except _ANY_EXCEPTION as exc:
        failure = f"{type(exc).__name__}: {exc}"  # only its text: the error itself would keep the film in memory
    audio = fw_decode_audio(audio_path, sampling_rate=sampling_rate)
    logger.warning("[VAD] The speech scan didn't work in pieces and had the whole sound in memory for a while: %s", failure)
    return audio


#: Upper bound on one ffmpeg decode. process_exec.run_capture defaults to timeout=None,
#: which waits forever -- so an ffmpeg wedged on a damaged container (or a stalled network
#: mount) held the calling task with nothing to say why. Generous rather than tight: a
#: 20-minute source decoded on a busy CPU is minutes of real work, and killing a slow but
#: healthy decode would be worse than the hang.
#: float_env, not float(): this is read at import, so a ValueError here aborts startup
#: before any log line names the variable. An empty VAD_FFMPEG_TIMEOUT_SEC= in a .env file
#: is an ordinary way to write "leave it at the default" and must behave like one.
_CONFIGURED_FFMPEG_TIMEOUT_SEC = config_paths.float_env("VAD_FFMPEG_TIMEOUT_SEC", 1800.0, minimum=0.0)

#: None rather than 0. ``minimum=0.0`` admits a literal 0, and run_capture forwards its
#: timeout to asyncio -- where 0 means "expire immediately", so every decode would fail
#: instantly with a timeout. Nobody writes VAD_FFMPEG_TIMEOUT_SEC=0 to mean that; they mean
#: "no limit", which is what None is on this call.
FFMPEG_DECODE_TIMEOUT_SEC = _CONFIGURED_FFMPEG_TIMEOUT_SEC or None


def _slice_bytes(audio_path: str, duration: float | None) -> int:
    """The size of a slice as 16 kHz mono 16-bit. To the end of the file, the standardized WAV it is cut from has that format already."""
    return int(duration * 32000) if duration else os.path.getsize(audio_path)


def extract_slice_to_file(audio_path: str, start_offset: float, duration: float) -> str:
    """Extract [start_offset, start_offset+duration) into a new temp WAV file, returning its path.

    Unlike decode_audio (which extracts to a temp file internally and immediately deletes
    it after decoding to a numpy array), the caller here needs the path to persist:
    IsolatedEngine runs in a worker subprocess and can only be handed a path, never
    decoded samples -- passing an array raises TypeError there. The caller owns the
    returned file and must remove it.
    """
    # abspath: the caller keeps this path and hands it to an engine that may run in a
    # worker process with a different working directory, where a relative configured temp
    # dir resolves somewhere else entirely.
    folder = os.path.abspath(config.get_temp_dir(required_bytes=_slice_bytes(audio_path, duration)))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=folder) as tmp:
        temp_path = tmp.name
    try:
        cmd = _build_ffmpeg_decode_cmd(audio_path, temp_path, start_offset=start_offset, duration=duration)
        process_exec.run_capture(cmd, timeout=FFMPEG_DECODE_TIMEOUT_SEC, check=True)
    except BaseException:
        # The caller owns the file only on success; a failed decode must not leave one
        # behind, because nothing downstream ever learns the path to clean it up.
        with suppress(OSError):
            os.remove(temp_path)
        raise
    return temp_path


def _should_decode_directly(start_offset: float | None = None, duration: float | None = None) -> bool:
    return start_offset is None and duration is None


def _decode_audio_slice_with_ffmpeg(
    fw_decode_audio: DecodeAudioCallable,
    audio_path: str,
    start_offset: float | None = None,
    duration: float | None = None,
) -> AudioBuffer:
    temp_path = None
    try:
        # With its size: the rest of a long film after a pause didn't fit on a nearly full tmpfs, and the scan of it failed.
        folder = config.get_temp_dir(required_bytes=_slice_bytes(audio_path, duration))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=folder) as tmp:
            temp_path = tmp.name
        cmd = _build_ffmpeg_decode_cmd(audio_path, temp_path, start_offset=start_offset, duration=duration)
        process_exec.run_capture(cmd, timeout=FFMPEG_DECODE_TIMEOUT_SEC, check=True)
        return fw_decode_audio(temp_path, sampling_rate=16000)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.debug("[VAD] Failed to remove temporary decode file: %s", temp_path)


def _build_ffmpeg_decode_cmd(
    audio_path: str,
    output_path: str,
    start_offset: float | None = None,
    duration: float | None = None,
) -> list[str]:
    ffmpeg_threads = str(max(1, int(getattr(config, "FFMPEG_THREADS", 1))))
    cmd = ["ffmpeg", "-threads", ffmpeg_threads, "-y"]
    if start_offset:
        cmd += ["-ss", str(start_offset)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", audio_path, *utils.STANDARD_AUDIO_FLAGS, "-f", "wav", output_path]
    return cmd


class SpeechScanError(RuntimeError):
    """The speech scan itself failed, which is not the same as finding no speech."""


def get_speech_timestamps(audio, threshold=0.35, min_silence_duration_ms=500, speech_pad_ms=500, *, strict=False):
    """
    Identify regions of active speech within a numpy audio buffer (16kHz mono).
    Returns a list of dictionaries with 'start' and 'end' keys in seconds.
    A scan that fails returns an empty list too, unless ``strict``: then it raises
    SpeechScanError, for a caller that decodes only what the scan found and would lose the film.
    """
    fw_get_vad_ts, vad_opts_class, _ = lazy_import_vad()
    if fw_get_vad_ts is None:
        return _no_regions("faster-whisper, which runs the speech scan, is not installed", strict)

    try:
        # Configure VAD options
        vad_options = vad_opts_class(threshold=threshold, min_silence_duration_ms=min_silence_duration_ms, speech_pad_ms=speech_pad_ms)

        # Execute VAD inference
        # Input 'audio' must be 16kHz mono float32 numpy array
        speech_ts = fw_get_vad_ts(audio, vad_options=vad_options)

        # Convert sample counts (at 16kHz) to seconds
        return [{"start": round(ts["start"] / 16000, 3), "end": round(ts["end"] / 16000, 3)} for ts in speech_ts]
    except _ANY_EXCEPTION as e:
        return _no_regions(e, strict)


def _no_regions(failure: Exception | str, strict: bool) -> list:
    """What a failed scan gives its caller: the error when it asked for it, else an empty list and a warning."""
    if strict:
        raise SpeechScanError(str(failure))
    logger.warning("[VAD] Unified segment analysis failed: %s", failure)
    return []


def get_speech_timestamps_from_path(audio_path, threshold=0.35, **kwargs):
    """Helper to run VAD directly on a file path."""
    # kwargs can contain: min_silence_duration_ms, speech_pad_ms, start_offset, duration, strict
    min_silence = kwargs.get("min_silence_duration_ms", 500)
    speech_pad = kwargs.get("speech_pad_ms", 500)
    start_offset = kwargs.get("start_offset")
    duration = kwargs.get("duration")
    strict = bool(kwargs.get("strict"))

    try:
        audio = decode_audio(audio_path, start_offset=start_offset, duration=duration, for_scan=True)
        results = get_speech_timestamps(audio, threshold, min_silence, speech_pad, strict=strict)
        # If we had an offset, we must shift the results back to the original timeline
        if start_offset:
            for ts in results:
                ts["start"] += start_offset
                ts["end"] += start_offset
        return results
    except (ImportError, RuntimeError, process_exec.CommandExecutionError, process_exec.CommandTimeoutError, OSError, ValueError) as e:
        if strict:
            raise SpeechScanError(str(e)) from e
        logger.exception("[VAD] File decoding failed: %s", e)
        return []
