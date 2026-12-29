"""Selective vocal isolation: run UVR only where the sound tagger hears music, decode the rest from the mix.

Off by default (``SELECTIVE_ISOLATION_MUSIC=0``); a request's ``selective_isolation`` overrides it.
With a threshold set, a request that isolates vocals is first tagged (the PANNs tagger the sung
lines already use, now also reading AudioSet's Music). The seconds where Music reaches the
threshold are padded and joined into stretches. Those stretches alone are cut from the isolation
input (the full-band source when ``UVR_FULL_BAND`` prepared one), joined end to end and isolated in
one UVR call, so there is no per-stretch start-up cost. The vocal stem is then laid back into the
16 kHz mix at its stretches, with short crossfades at each edge, and that file is decoded.

No music at all skips UVR; music over nearly all of the file isolates it whole, as before. Any
failure (no tagger weights, ffmpeg, UVR) falls back to full isolation, with a warning. Only a disk
too full for the stretches doesn't: the whole file needs more room, so the mix is decoded. Each phase
is timed in the log (``[SelectiveIso]``) and in the task's ``selective_isolation`` record, which
/history returns, so its cost can be set against the UVR time it saves.

The tags are kept for the request, so the sung-lines pass (sung_lines._steps) reuses them instead
of tagging the same audio again.

Measured so far only as a splice of two existing runs (window 9, nine titles, 2026-12-17): at 0.5,
41% of the audio isolated, about 80% of full isolation's WER gain and 70% of its extra kept lines
retained. The end-to-end run on the Arc A380 is next.
"""

from __future__ import annotations

import contextvars
import logging
import os
import time
import uuid
import wave
from typing import Any, Callable, Optional

import numpy as np

from modules.core import config, config_sung, config_uvr, process_exec, utils
from modules.inference import scheduler
from modules.inference.engines.worker_channel import WorkerTimeoutError
from modules.inference.pipeline import full_band_isolation, sound_tagger, sung_models, vad
from modules.inference.pipeline.preprocessing import stems

logger = logging.getLogger(__name__)

_RATE = 16000
#: Seconds added on each side of a music second, and the widest gap two stretches are joined across.
PAD_SEC, BRIDGE_SEC = 2.0, 5.0
#: Above this share of the file in stretches, the whole file is isolated: splicing would save little.
WHOLE_FILE_SHARE = 0.9
#: Crossfade at each stretch edge, between the mix and the vocal stem.
FADE_SEC = 0.05
_LOAD_ERRORS = (OSError, RuntimeError, ValueError, KeyError, ImportError, MemoryError)

#: This request's tags: (mix path, step seconds, (steps, 3) Speech/Singing/Music, audio seconds).
_TAGS: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar("selective_isolation_tags", default=None)


def threshold() -> float:
    """This request's Music threshold: its ``selective_isolation``, else ``SELECTIVE_ISOLATION_MUSIC``; 0 is off."""
    requested = getattr(utils.THREAD_CONTEXT, "selective_isolation", None)
    value = config_uvr.SELECTIVE_ISOLATION_MUSIC if requested is None else requested
    return min(max(float(value), 0.0), 1.0)


def from_request(value: Any) -> Optional[float]:
    """A request's ``selective_isolation`` as a threshold in [0, 1], or None when absent or unreadable."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return min(max(number, 0.0), 1.0) if np.isfinite(number) else None


def isolate(audio_path: str, unit_id: Any, run_isolation: Callable, pause: Optional[Callable[[], Any]] = None) -> str:
    """The path to decode: the whole file isolated, or only its music stretches, by :func:`threshold`."""
    _TAGS.set(None)
    _RECORD.set(None)
    level = threshold()
    if level <= 0:
        return _whole(audio_path, unit_id, run_isolation)
    started = time.monotonic()
    try:
        mix, steps = _tag(audio_path, pause)
    except _LOAD_ERRORS as exc:
        exc.__traceback__ = None  # it holds the film's samples, and the whole file needs that memory
        logger.warning("[SelectiveIso] Tagging failed (%s: %s); isolating the whole file.", type(exc).__name__, exc)
        _record(threshold=level, outcome=f"fallback: tagging {type(exc).__name__}", tag_sec=round(time.monotonic() - started, 1))
        return _whole(audio_path, unit_id, run_isolation)
    spans = stretches(steps[:, 2], level, config_sung.SUNG_LINES_TAGGER_STEP_SEC, len(mix) / _RATE)
    share = _report(spans, level, len(mix) / _RATE, time.monotonic() - started)
    _record(threshold=level, total_sec=round(len(mix) / _RATE, 1), tag_sec=round(time.monotonic() - started, 1))
    path = _isolate_by_share(audio_path, mix, spans, share, (unit_id, run_isolation))
    del mix  # the whole file needs that memory
    return path or _whole(audio_path, unit_id, run_isolation)


def _isolate_by_share(audio_path: str, mix: np.ndarray, spans: list, share: float, isolation: tuple) -> Optional[str]:
    """No music: the mix as it is. Music nearly throughout: None, for the whole file. Otherwise the stretches alone."""
    _record(stretches=len(spans), isolated_sec=round(sum(e - s for s, e in spans), 1), share=round(share, 3))
    if not spans:
        logger.info("[SelectiveIso] No music: vocal isolation skipped.")
        _record(outcome="no music")
        return audio_path
    if share >= WHOLE_FILE_SHARE:
        logger.info("[SelectiveIso] Music over %.0f%% of the file: isolating it whole.", 100 * share)
        _record(outcome="whole file")
        return None
    try:
        path = _isolate_stretches(audio_path, mix, spans, *isolation)
    except _LOAD_ERRORS as exc:
        exc.__traceback__ = None  # as above
        return _after_failure(audio_path, exc)
    _record(outcome="stretches")
    return path


def _after_failure(audio_path: str, error: Exception) -> Optional[str]:
    """The stretches failed: None, for the whole file, or the mix as it is when the disk is full, as that needs more room."""
    if isinstance(error, WorkerTimeoutError):
        raise error  # the card hangs, and the whole file would only wait for it as long again
    if stems.full_disk_code(error) is not None:
        logger.warning("[SelectiveIso] The disk is too full for the music stretches; decoding the unseparated audio.")
        _record(outcome="skipped: the disk is full")
        stems.note_disk_full_for_client()
        if not isinstance(error, stems.SeparationDiskFullError):  # that one told the job already, and named the folder
            scheduler.update_task_metadata(isolation="skipped", isolation_skip_reason=f"the disk is full: {error}")
        return audio_path
    logger.warning("[SelectiveIso] Stretch isolation failed (%s: %s); isolating the whole file.", type(error).__name__, error)
    _record(outcome=f"fallback: {type(error).__name__}")
    # The stretches' mark goes, the whole file's counts.
    scheduler.update_task_metadata(isolation=None, isolation_skip_reason=None, isolation_cpu_reason=None)
    return None


#: This request's record, also written to its task (``selective_isolation`` in /history).
_RECORD: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("selective_isolation_record", default=None)


def _record(**fields: Any) -> None:
    """Add ``fields`` to this request's record and write it to the task, for /history."""
    record = dict(_RECORD.get() or {}, **fields)
    _RECORD.set(record)
    scheduler.update_task_metadata(selective_isolation=record)


def _record_times(times: dict) -> None:
    """Each phase's seconds, as ``<phase>_sec`` in the record."""
    _record(**{f"{phase}_sec": round(sec, 1) for phase, sec in times.items()})


def _whole(audio_path: str, unit_id: Any, run_isolation: Callable) -> str:
    return full_band_isolation.isolate_from_best_input(audio_path, unit_id, run_isolation)


def _report(spans: list, level: float, total_sec: float, tagged_sec: float) -> float:
    """Log what the tagger found and return the share of the file in stretches."""
    music_sec = sum(e - s for s, e in spans)
    share = music_sec / total_sec if total_sec else 0.0
    logger.info(
        "[SelectiveIso] Music >= %.2f: %d stretch(es), %.0f s of %.0f s (%.0f%%); tagging %.1f s.",
        level,
        len(spans),
        music_sec,
        total_sec,
        100 * share,
        tagged_sec,
    )
    return share


def cached_seconds(mix_path: str) -> Optional[float]:
    """The length of the audio this request tagged, when it tagged ``mix_path``, else None."""
    cached = _TAGS.get()
    return cached[3] if cached is not None and cached[0] == mix_path else None


def cached_steps(mix_path: str, step_sec: float) -> Optional[np.ndarray]:
    """The Speech/Singing tags this request already computed for ``mix_path`` at ``step_sec``, or None."""
    cached = _TAGS.get()
    if cached is None or cached[0] != mix_path or cached[1] != step_sec:
        return None
    return cached[2][:, :2]


def stretches(music: np.ndarray, level: float, step_sec: float, total_sec: float) -> list[tuple[float, float]]:
    """``(start, end)`` seconds where ``music`` reaches ``level``: padded by PAD_SEC, joined across BRIDGE_SEC."""
    spans: list[list[float]] = []
    for index in np.flatnonzero(np.asarray(music) >= level):
        _add(spans, max(0.0, index * step_sec - PAD_SEC), min(total_sec, (index + 1) * step_sec + PAD_SEC))
    return [(round(s, 3), round(e, 3)) for s, e in spans if e > s]


def _add(spans: list, start: float, end: float) -> None:
    """Extend the last span when ``start`` is within BRIDGE_SEC of its end, else open a new one."""
    if spans and start - spans[-1][1] <= BRIDGE_SEC:
        spans[-1][1] = max(spans[-1][1], end)
    else:
        spans.append([start, end])


def splice(mix: np.ndarray, stem: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    """``mix`` with each span replaced by the next piece of ``stem`` (the spans' audio end to end), crossfaded."""
    out = np.array(mix, dtype=np.float32, copy=True)
    fade = int(FADE_SEC * _RATE)
    position = 0
    for start_sec, end_sec in spans:
        start, end = int(round(start_sec * _RATE)), min(len(out), int(round(end_sec * _RATE)))
        length = end - start
        piece = np.zeros(length, dtype=np.float32)
        available = stem[position:][:length]
        piece[: len(available)] = available
        position += length
        weight = np.ones(length, dtype=np.float32)
        edge = min(fade, length // 2)
        if edge:
            ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
            weight[:edge], weight[-edge:] = ramp, ramp[::-1]
        out[start:end] = out[start:end] * (1.0 - weight) + piece * weight
    return out


def _tag(audio_path: str, pause: Optional[Callable[[], Any]]) -> tuple[np.ndarray, np.ndarray]:
    mix = np.asarray(vad.decode_audio(audio_path), dtype=np.float32)
    step_sec = config_sung.SUNG_LINES_TAGGER_STEP_SEC
    steps = sound_tagger.tags(mix, sung_models.tagger_weights(), pause, step_sec, music=True)
    _TAGS.set((audio_path, step_sec, steps, len(mix) / _RATE))
    return mix, steps


def _isolate_stretches(audio_path: str, mix: np.ndarray, spans: list, unit_id: Any, run_isolation: Callable) -> str:
    times: dict = {}
    joined = _temp_path("music", full_band_isolation.input_bytes(sum(e - s for s, e in spans)))
    try:
        _timed(times, "cut", lambda: _cut_from_input(audio_path, spans, joined))
        stem_path = _timed(times, "uvr", lambda: run_isolation(joined, unit_id, force=True))
        try:
            if stem_path == joined:
                raise stems.input_given_back()
            out = _timed(times, "splice", lambda: _splice_to_file(mix, stem_path, spans))
        finally:
            if stem_path != joined:
                utils.secure_remove(stem_path)
    finally:
        utils.secure_remove(joined)
        _record_times(times)
    logger.info(
        "[SelectiveIso] %d stretch(es), %.0f s isolated in one UVR call: cut %.1f s, UVR %.1f s, splice %.1f s.",
        len(spans),
        sum(e - s for s, e in spans),
        times["cut"],
        times["uvr"],
        times["splice"],
    )
    return out


def _timed(times: dict, phase: str, step: Callable[[], Any]) -> Any:
    """Run ``step``, recording its seconds under ``phase`` whether it succeeds or not."""
    started = time.monotonic()
    try:
        return step()
    finally:
        times[phase] = time.monotonic() - started


def _cut_from_input(audio_path: str, spans: list, joined: str) -> None:
    """Cut the spans from the isolation input (the full-band source when one was prepared), then drop it."""
    source = full_band_isolation.isolation_input(audio_path)
    try:
        _cut(source, spans, joined)
    finally:
        if source != audio_path:
            utils.secure_remove(source)


def _splice_to_file(mix: np.ndarray, stem_path: str, spans: list) -> str:
    """Write the spliced audio to a new temp WAV; on any failure the half-made file is removed."""
    out = _temp_path("spliced", 2 * len(mix))
    try:
        _write_wav(out, splice(mix, np.asarray(vad.decode_audio(stem_path), dtype=np.float32), spans))
    except BaseException:
        utils.secure_remove(out)
        raise
    return out


def _cut(source: str, spans: list, out: str) -> None:
    """Write ``source``'s spans, end to end, to ``out`` at the source's own rate and channels."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", source, "-filter_complex", _graph(spans)]
    command += ["-map", "[out]", "-c:a", "pcm_s16le", out]
    process_exec.run_capture(command, timeout=max(300.0, sum(e - s for s, e in spans)), check=True)


def _graph(spans: list) -> str:
    """The filter graph: ``atrim`` cuts each span to the sample, ``concat`` joins them.

    Sample-accurate, so each stretch keeps its exact length and the stem can be laid back by
    position (``aselect`` keeps whole frames and would drift a frame per stretch).
    """
    count = len(spans)
    parts = [f"[0:a]asplit={count}" + "".join(f"[s{k}]" for k in range(count))]
    parts += [f"[s{k}]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[p{k}]" for k, (s, e) in enumerate(spans)]
    parts.append("".join(f"[p{k}]" for k in range(count)) + f"concat=n={count}:v=0:a=1[out]")
    return ";".join(parts)


def _write_wav(path: str, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.Wave_write(path) as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(_RATE)
        handle.writeframes(pcm.tobytes())


def _temp_path(kind: str, size: int) -> str:
    """A new file's path, on the disk when ``size`` bytes don't fit into the RAM folder."""
    return os.path.join(config.get_temp_dir(required_bytes=size), f"selective-{kind}-{uuid.uuid4().hex}.wav")
