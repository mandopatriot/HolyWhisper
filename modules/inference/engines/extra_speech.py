"""Extra speech regions: stretches the decoder must hear although the speech VAD left them out.

``SUNG_LINES_RECOVER`` (``modules/inference/pipeline/sung_lines.py``) sends the sound tagger's
sung seconds on an isolated request. Silero reads much singing on a vocal stem as non-speech,
so the decode mask zeroed it and the decoder never wrote those lines. The engines join these
regions to their own VAD regions before the audio is masked (INTEL-WHISPER) or compacted
(FASTER-WHISPER); nothing else about the decode changes.

The regions travel in the transcribe call under :data:`KEY` as ``[{"start": s, "end": s}]`` in
seconds on the decoded file's timeline, unpadded: each engine pads them as it pads speech.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import threading
from typing import Any, Iterator, List

logger = logging.getLogger(__name__)

#: The transcribe keyword the regions travel under.
KEY = "extra_speech_regions"

_SAMPLE_RATE = 16000
_LOCAL = threading.local()
_INSTALL_LOCK = threading.Lock()
_INSTALLED: List[Any] = []  # the wrapper put into faster_whisper.transcribe, once
_WARNED: List[bool] = []  # whether the "can't reach faster-whisper's VAD" warning was logged


def take(kwargs: dict) -> List[dict]:
    """Remove the regions from a transcribe call's ``kwargs`` and return them, sorted and joined.

    Entries that aren't a ``start`` before an ``end`` are dropped; no regions is ``[]``.
    """
    raw = kwargs.pop(KEY, None) or []
    spans = []
    for region in raw:
        start, end = float(region["start"]), float(region["end"])
        if end > start >= 0.0:
            spans.append({"start": start, "end": end})
    return joined(spans, [])


def take_if_masked(kwargs: dict) -> List[dict]:
    """:func:`take`, but ``[]`` when the call's ``vad_filter`` is off: without a mask nothing is hidden.

    The key is removed either way, so it never reaches the engine's own options.
    """
    regions = take(kwargs)
    return regions if kwargs.get("vad_filter") else []


def joined(regions: List[dict], extra: List[dict]) -> List[dict]:
    """``regions`` and ``extra`` (seconds) as one sorted list with overlaps merged."""
    out: List[dict] = []
    for region in sorted([*regions, *extra], key=lambda r: float(r["start"])):
        start, end = float(region["start"]), float(region["end"])
        if out and start <= out[-1]["end"]:
            out[-1]["end"] = max(out[-1]["end"], end)
        else:
            out.append({"start": start, "end": end})
    return out


def padded(regions: List[dict], pad_sec: float, total_sec: float) -> List[dict]:
    """``regions`` widened by ``pad_sec`` each side, kept inside ``[0, total_sec]``, and joined."""
    return joined([{"start": max(0.0, r["start"] - pad_sec), "end": min(total_sec, r["end"] + pad_sec)} for r in regions], [])


def shifted(call: dict, start: float) -> dict:
    """``call`` for a slice of the file that begins at ``start``: its regions moved onto the slice."""
    regions = call.get(KEY)
    if not regions:
        return call
    moved = [{"start": max(0.0, r["start"] - start), "end": r["end"] - start} for r in regions if r["end"] > start]
    return {**call, KEY: moved}


@contextlib.contextmanager
def faster_whisper_vad(regions: List[dict]) -> Iterator[None]:
    """While open, faster-whisper's VAD in this thread also returns ``regions``.

    faster-whisper runs its VAD inside ``WhisperModel.transcribe`` before it returns, and then
    compacts the audio to what the VAD found and maps segment times back itself. Joining the
    regions there keeps all of that. The wrapper is installed once and reads a thread-local
    list, so a call in another thread, or one with nothing to add, is untouched.
    """
    if not regions or not _install():
        yield
        return
    _LOCAL.regions = regions
    try:
        yield
    finally:
        _LOCAL.regions = None


def faster_whisper_reachable() -> bool:
    """Whether faster-whisper's VAD can take the regions; logs one WARNING when it can't.

    The hook replaces ``faster_whisper.transcribe.get_speech_timestamps``. A faster-whisper
    that renames or moves it would otherwise turn recovery off without a word, so the
    engine asks this when it loads and the decode asks again before installing.
    """
    try:
        module = importlib.import_module("faster_whisper.transcribe")
    except ImportError:
        return False
    if callable(getattr(module, "get_speech_timestamps", None)):
        return True
    if not _WARNED:
        _WARNED.append(True)
        logger.warning(
            "[Sung] SUNG_LINES_RECOVER and SUNG_LINES_RECOVER_SPEECH can't reach faster-whisper's VAD (faster_whisper.transcribe."
            "get_speech_timestamps is gone); sung lines and tagged speech are not recovered on FASTER-WHISPER."
        )
    return False


def _install() -> bool:
    """Put the wrapper in place once; False when faster-whisper's VAD can't be reached.

    Through ``vad.wrap_patched_vad``: the server's VAD module re-patches faster-whisper on
    every audio decode, and the wrapper has to survive that rather than be replaced by it.
    """
    if not faster_whisper_reachable():
        return False
    with _INSTALL_LOCK:
        if not _INSTALLED:
            vad = importlib.import_module("modules.inference.pipeline.vad")
            if not vad.wrap_patched_vad(_remembered):
                return False
    return True


def _remembered(detect: Any) -> Any:
    _INSTALLED[:] = [_wrapped(detect)]
    return _INSTALLED[0]


def _wrapped(detect: Any) -> Any:
    def get_speech_timestamps(audio: Any, vad_options: Any = None, sampling_rate: int = _SAMPLE_RATE, **kwargs: Any) -> List[dict]:
        found = detect(audio, vad_options, sampling_rate, **kwargs)
        extra = getattr(_LOCAL, "regions", None)
        if not extra:
            return found
        return in_samples(found, extra, pad_ms=float(getattr(vad_options, "speech_pad_ms", 400)), total=len(audio), rate=sampling_rate)

    return get_speech_timestamps


def in_samples(found: List[dict], extra: List[dict], *, pad_ms: float, total: int, rate: int = _SAMPLE_RATE) -> List[dict]:
    """faster-whisper's speech chunks (samples) joined with ``extra`` (seconds, padded by ``pad_ms``)."""
    seconds = [{"start": c["start"] / rate, "end": c["end"] / rate} for c in found]
    merged = joined(seconds, padded(extra, pad_ms / 1000.0, total / rate))
    return [{"start": int(round(r["start"] * rate)), "end": min(total, int(round(r["end"] * rate)))} for r in merged]
