"""A decode that gives the worker back when it is paused, and picks up where it stopped.

Cooperative preemption pauses a transcription so a priority task -- language detection for a
subtitle client, typically -- can borrow its hardware unit. The pause used to happen *inside*
the decode's segment stream: the consumer blocked between two segments while the worker
channel stayed open, and an isolated engine holds the channel lock for the life of a stream.
On a host with one unit and one worker, the priority task then needed that same channel for
its own detection, and waited for it forever while the paused task waited for the priority
task. Measured on the Intel NUC (2026-09-12): one detect-language request from Bazarr
during a long-form transcription wedged the service for hours -- 41 requests queued, the
health check unanswered, load average 0.2.

The channel was built for the opposite: abandoning a stream cancels the worker-side decode
and keeps the model loaded, so a pause can cost the channel nothing. This module is that
contract's consumer. A decode asks, before each segment, whether a pause is pending; when
one is, it closes the stream, waits in the ordinary preemption flow, and then issues a new
call for what is left -- the remaining clips from the end of the last consumed segment, or,
for a whole-file decode, the speech the VAD finds after that point. Segments already in hand
are kept; nothing is decoded twice.

INTEL-WHISPER hands over all the lines of a five-minute chunk at once. The worker is told of a pause
at the first of them, sends the rest and stops before the next chunk. With only the line in hand kept,
the rest of the chunk was decoded again after every pause.

A worker that dies natively in the middle of a word-timestamp decode is resumed the same way.
OpenVINO GenAI's word-timestamp pass can crash the INTEL-WHISPER worker (openvino.genai#5262: a
window one mel frame long), and on an Arc A380 (2026-12-16) it did so 13 minutes into a
54-minute episode, every time, which returned HTTP 500 for the whole request. The isolated
engine already retries a crash before the first segment without word timestamps; a crash
after segments were returned is resumed here, from the last kept segment's end, with word
timestamps off for phrases_span() and back on at the first pause after it, so one bad window
costs a film its word timings only around that window.

Clips are only for engines that decode them (engine_registry.CLIP_TIMESTAMP_ENGINES). A
whole-file decode on any other engine resumes on a slice of the file from the same point,
with its original call (resume_tail): handed clips, INTEL-WHISPER decoded
the whole file again from 0 s without VAD.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Callable

from modules.core import config, temp_sweep, utils
from modules.inference import scheduler
from modules.inference.engines import extra_speech, fw_flat_redecode, worker_channel
from modules.inference.pipeline import vad
from modules.inference.pipeline.preprocessing import finished_pieces, isolated, stems
from modules.inference.runtime import model_segment_processing, resume_tail, speech_clips, vad_threshold
from modules.inference.runtime.concurrency import _determine_preemption_needed, _get_current_task_info

logger = logging.getLogger(__name__)

#: How far past its target an INTEL-WHISPER chunk can end: find_split_points looks for a silent gap up to
#: 60 s either side of the target (intel_engine._resolve_next_split_point).
CHUNK_SPLIT_SLACK_SEC = 60.0

#: How long a pause goes on taking lines that are already decoded: a worker that hangs doesn't hold up the priority task.
READY_LINES_SEC = 1.0

#: How far past phrases_span() the end of the words-off pass may move to reach a pause.
PAUSE_SEARCH_SEC = 60.0

#: How long before that end the speech scan begins, so it already hears a line that runs across it.
PAUSE_SEARCH_LEAD_SEC = 2.0


def phrases_span() -> float:
    """After a worker crash on a word-timestamp decode, how far past the last kept segment words stay off.

    The longest an INTEL-WHISPER chunk can be: its configured length (INTEL_ASR_CHUNK_DURATION, 300 s by
    default) plus the split slack. A chunk's segments can all arrive only when it completes, so the last
    kept end may be the crashed chunk's start; this span still covers the rest of it, and past it words
    come back on.
    """
    return float(getattr(config, "INTEL_ASR_CHUNK_DURATION", 300)) + CHUNK_SPLIT_SLACK_SEC


def preemption_pending() -> bool:
    """Whether a priority task has asked for this task's unit -- without waiting for anything.

    The blocking check (:func:`concurrency._check_preemption`) is what a task calls once it
    holds no worker channel; this is what it asks while it still does.
    """
    if scheduler.abandoned.pending():
        return True  # the stream is closed first, then the blocking check stops the job
    _, _, unit_id, _, is_priority, _ = _get_current_task_info()
    if is_priority or not unit_id:
        return False
    return _determine_preemption_needed(unit_id)[0]


def _pause_once_read(model, pending: Callable[[], bool], asked_at: list[float]) -> Callable[[], bool]:
    """``pending``, but the lines of the piece in hand are taken first, for READY_LINES_SEC at most. A stop never waits."""

    def pause() -> bool:
        if not pending():
            return False
        if scheduler.abandoned.pending() or not (asked_at or _worker_told(model)):
            return True
        asked_at.append(time.monotonic())
        left = asked_at[0] + READY_LINES_SEC - asked_at[-1]
        return left <= 0 or not model.next_segment_is_ready(left)

    return pause


def _worker_told(model) -> bool:
    """Whether ``model`` runs in a worker that ends its stream after the piece in hand, and has now been asked to."""
    return getattr(type(model), "IS_ISOLATED_ENGINE", False) is True and model.pause_before_next_piece()


class _PausePending(Exception):
    """Raised from inside a worker stream to abandon it; the blocking wait follows outside."""


def _abandon_if_pause_pending() -> None:
    if preemption_pending():
        raise _PausePending


def _isolate_to_the_end() -> None:
    """The yield of a job that has given up its isolation once: a priority task waits for the unit now, or takes another.

    Only a lost client or a stop still ends the isolation. The pause stays asked for, so the job pauses right after it.
    When the finished pieces are kept, a pause ends it too, but only after this start has put a new piece aside. So every
    interruption leaves the film at least one piece further on, however many questions come.
    """
    if scheduler.abandoned.pending():
        raise _PausePending
    if finished_pieces.this_start_has_one():
        _abandon_if_pause_pending()
    if not getattr(utils.THREAD_CONTEXT, "isolation_wait_logged", False) and preemption_pending():
        utils.THREAD_CONTEXT.isolation_wait_logged = True
        unit_id = _get_current_task_info()[2]
        logger.info(
            "[UVR] A language detection waits for %s: a film's vocal isolation is running there and won't be interrupted again%s",
            unit_id,
            finished_pieces.if_kept(" before it has finished a new piece"),
        )


@contextlib.contextmanager
def _way_to_pause():
    """The yield for one separation. After a job has given one up, the scheduler hears that its film stays on the unit."""
    if not getattr(utils.THREAD_CONTEXT, "isolation_given_up", False):  # the job's, new with every request
        yield _abandon_if_pause_pending
        return
    with scheduler.staying(_get_current_task_info()[2]):
        yield _isolate_to_the_end


@finished_pieces.removed_afterwards()
def separate(preprocessor, audio_path: str, *, force: bool, stage: str, preemption_check) -> str:
    """Run vocal isolation on ``preprocessor``, releasing its worker whenever a pause is pending.

    An isolated preprocessing manager streams its separation over a channel it holds for the
    stream's life, and its ``yield_cb`` contract is that a callback which *raises* cancels the
    worker-side separation and frees the channel. The pipeline's blocking check inside that
    stream is what deadlocked the NUC's second run (the priority task's own montage UVR needed
    the channel). So the yield only asks; when a pause is pending it abandons the stream, the
    ordinary wait runs with the channel free, and the separation is started again. That
    happens once for a job, however many separations it has: with a question every minute a
    film never got through. The scheduler hears of it, so a new question asks another film, if
    there is one. When its finished pieces are kept (``UVR_KEEP_PIECES``) it goes on with them
    and may be interrupted more often. An in-process manager has no channel and keeps the
    blocking yield it always had, which costs nothing.

    Leftover stems go first, but none another job may still be decoding.
    """
    temp_sweep.sweep([config.PREPROCESSING_CACHE_DIR], temp_sweep.MAX_AGE_SEC + scheduler.longest_job_sec())
    if getattr(preprocessor, "yield_may_block", True):
        return record_skip(preprocessor.preprocess_audio(audio_path, force=force, yield_cb=preemption_check, stage=stage), stage)
    while True:
        try:
            with _way_to_pause() as yield_cb:
                return record_skip(preprocessor.preprocess_audio(audio_path, force=force, yield_cb=yield_cb, stage=stage), stage)
        except _PausePending:
            scheduler.abandoned.check()
            utils.THREAD_CONTEXT.isolation_given_up = True
            logger.info("[UVR] Paused during %s; the preprocessing worker is released for the priority task", stage)
            preemption_check()
            logger.info("[UVR] Resuming %s %s", stage, finished_pieces.if_kept("with its finished pieces", "from the start"))
            stems.clear_cpu_fallback(stage)


def record_skip(path: str, stage: str) -> str:
    """Mark the task when the film's isolation was skipped, so /history shows it rather than a silent quality drop."""
    reason = stems.take_isolation_skip()
    if reason:
        logger.warning("[UVR] This job runs on the unseparated audio: isolation was skipped (%s).", reason)
    if reason and stage == stems.FILM_STAGE:  # a language check's clip says nothing about the film
        scheduler.update_task_metadata(isolation="skipped", isolation_skip_reason=reason)
    return path


def decode(model, processed_path: str, call: dict, clips: list | None, *, consume: dict, progress_window=None) -> tuple:
    """Run one decoder call to completion, pausing and resuming as many times as it takes.

    ``call`` is the transcribe kwargs for the whole span; ``clips`` the padded regions it
    covers (None for a whole-file call). Returns ``(segments, info)`` with ``info`` from the
    first call, which is the one that detected the language. A worker crash in the middle of
    a word-timestamp pass is resumed like a pause, with word timestamps off for a while.
    """
    results: list = []
    info = None
    remaining = None
    phrases_until = None
    tail = resume_tail.applies(clips, model)
    consume = _with_room_after_a_wait(consume, model)
    while True:
        isolated.make_room_for(model)
        now, later, words = _next_pass(remaining, phrases_until)
        with _transcribed(model, processed_path, _with_words(call, words), now, info=info, tail=tail, bounded=bool(later)) as (
            segments,
            call_info,
        ):
            info = info or call_info
            watched = _CrashWatch(segments, watch=words and bool(call.get("word_timestamps")))
            part, *asked = _consume(watched, info, consume, progress_window, model=model)
        results.extend(part)
        context = {
            "spans": _decoded_so_far(clips, remaining),
            "results": results,
            "info": info,
            "call": call,
            "path": processed_path,
            "tail": tail,
        }
        remaining, phrases_until = _after_pass(segments, watched.crash, asked, (later, phrases_until), consume=consume, context=context)
        if not remaining:
            return results, info


def _with_room_after_a_wait(consume: dict, model) -> dict:
    """The wait for a question also ends the worker it isolated in: the rest of the film is read next, and that takes memory too."""

    def _wait() -> None:
        consume["preemption_check"]()
        isolated.make_room_for(model)

    return {**consume, "preemption_check": _wait}


def _with_words(call: dict, words: bool) -> dict:
    """The call as it is, or with word timestamps off for a pass after a crash."""
    return call if words else {**call, "word_timestamps": False}


def _after_pass(segments, crash, asked: list, carry: tuple, *, consume: dict, context: dict) -> tuple:
    """``(what is left, until when words stay off)`` once a pass's stream has ended.

    ``asked`` is what _consume says of a pause, ``carry`` ``(the spans after this pass, the current words-off bound)``.
    """
    later, phrases_until = carry
    paused, waiting = asked
    if waiting:
        consume["preemption_check"]()
    if crash is not None:
        until = _after_crash(crash, segments, context)
        left = _left(context["spans"], context["results"], context["info"], context["path"], call=context["call"], tail=context["tail"])
        return left, until
    if paused:
        return _pause(segments, consume, **context), phrases_until
    return later, phrases_until


class _CrashWatch:
    """A segment stream that ends, rather than raises, when its worker dies natively.

    Only on a word-timestamp pass (``watch``) whose stream has actually returned words: that is the
    crash resumable here. The isolated engine itself retries a crash before the first segment
    without words, so a stream that has returned no words may already be that words-off retry, and
    its crash is raised. A timeout or an error the worker reported is raised as before.
    """

    def __init__(self, segments, *, watch: bool):
        self._segments = iter(segments)
        self._watch = watch
        self._words_seen = False
        self.crash: Exception | None = None

    def __iter__(self):
        return self

    def __next__(self):
        try:
            segment = next(self._segments)
        except worker_channel.WorkerError as exc:
            if not self._resumable(exc):
                raise
            self.crash = exc
            raise StopIteration from exc
        self._words_seen = self._words_seen or _has_words(segment)
        return segment

    def _resumable(self, exc: Exception) -> bool:
        """A native crash on a word-timestamp stream that has returned words."""
        return self._watch and self._words_seen and _crashed(exc)


def _has_words(segment) -> bool:
    """Whether a segment (an object, or an isolated worker's dict) carries word timings."""
    words = segment.get("words") if isinstance(segment, dict) else getattr(segment, "words", None)
    return bool(words)


def _crashed(exc: Exception) -> bool:
    """Whether a worker error means the worker died: not a reported failure, not a timeout."""
    return not isinstance(exc, (worker_channel.WorkerReportedError, worker_channel.WorkerTimeoutError))


def _after_crash(exc: Exception, segments, context: dict) -> float:
    """Log the crash and say until when word timestamps stay off."""
    _close(segments)
    results = context["results"]
    resume_at = _last_end(results)
    until = _at_a_pause(resume_at + phrases_span(), context)
    logger.warning(
        "[ASR] The worker died during a word-timestamp decode after %d segment(s) (%s); resuming from %.2fs "
        "with word timestamps off until %.2fs.",
        len(results),
        exc,
        resume_at,
        until,
    )
    return until


def _at_a_pause(until: float, context: dict) -> float:
    """``until``, or the end of the speech that runs across it: a cut inside a line gave its two halves as two lines.

    Later and never earlier, so the crashed chunk stays covered. Unchanged when that speech goes on past
    PAUSE_SEARCH_SEC, or when the scan fails.
    """
    duration = _duration(context["info"])
    stop = min(until + PAUSE_SEARCH_SEC, duration or math.inf)
    if stop <= until:
        return until
    end = _speech_end(until, stop, context)
    if end < stop - resume_tail.END_TOLERANCE_SEC:
        return end
    return stop if stop == duration else until


def _speech_end(at: float, stop: float, context: dict) -> float:
    """Where the speech at ``at`` ends, heard up to ``stop``: the VAD's, or the call's extra speech. ``at`` itself in a pause."""
    extra = _padded(context["call"].get(extra_speech.KEY) or [], stop)
    speech = extra_speech.joined(_speech_after(context["path"], at - PAUSE_SEARCH_LEAD_SEC, stop), extra)
    return next((region["end"] for region in speech if region["start"] <= at < region["end"]), at)


def _next_pass(remaining: list | None, phrases_until: float | None) -> tuple:
    """``(spans for this pass, spans after it, word timestamps on)``.

    Before any crash every pass decodes all that remains, words as the call asked. After one,
    what lies before ``phrases_until`` is decoded first with words off, the rest after it.
    """
    if remaining is None or phrases_until is None:
        return remaining, [], True
    before = _clipped(remaining, None, phrases_until)
    if before:
        return before, _clipped(remaining, phrases_until, None), False
    return remaining, [], True


def _clipped(spans: list, start: float | None, end: float | None) -> list:
    """The parts of ``spans`` inside ``[start, end)``, either bound open when None.

    A span whose end is not past its start runs to the end of the file (an unknown duration,
    resume_tail.remaining); cut at ``end`` it ends there, and left open it stays open.
    """
    low, high = _or(start, -math.inf), _or(end, math.inf)
    parts = (_clip_one(span, low, high) for span in spans)
    return [part for part in parts if part]


def _or(value: float | None, default: float) -> float:
    return default if value is None else value


def _clip_one(span: dict, low: float, high: float) -> dict | None:
    lo = max(float(span["start"]), low)
    hi = min(_span_end(span), high)
    if hi <= lo:
        return None
    return {"start": lo, "end": span["end"] if math.isinf(hi) else hi}


def _span_end(span: dict) -> float:
    end = float(span["end"])
    return end if end > float(span["start"]) else math.inf


@contextlib.contextmanager
def _transcribed(model, processed_path: str, call: dict, remaining: list | None, *, info, tail: bool, bounded: bool = False):
    """``(segments, info)`` for the next pass: the call itself, the call narrowed to the
    remaining clips, or -- on an engine that ignores clips -- the call on a slice of the file
    from where the last pass stopped (to the pass's last end when ``bounded``), removed again
    once the stream is consumed or abandoned."""
    if remaining is None or not tail:
        yield model.transcribe(processed_path, **_options(call, remaining))
        return
    end = remaining[-1]["end"] if bounded else None
    with resume_tail.decoding(model, processed_path, resume_tail.resumed_call(call, info), start=remaining[0]["start"], end=end) as opened:
        yield opened


def _consume(segments, info, consume: dict, progress_window, *, model) -> tuple:
    """``(segments, paused, waiting)``: whether the stream was left with more to decode, or ended by itself with a priority task waiting."""
    asked_at: list[float] = []
    part, paused = model_segment_processing.consume_until_pause(
        segments,
        info,
        consume["task"],
        pause_pending=_pause_once_read(model, consume.get("pause_pending") or (lambda: False), asked_at),
        progress_window=progress_window,
        progress_from=consume.get("progress_from", 0),
    )
    if not asked_at:
        return part, paused, False
    if paused:
        _log_cancelled(asked_at[0])
        return part, True, False
    stopped = model.stopped_early()
    if stopped:
        _log_pause("stopped by itself before its next piece", asked_at[0])
    return part, stopped, not stopped


def _log_cancelled(asked_at: float) -> None:
    """Only for a pause that waits: a worker whose client has left, or whose server stops, had no time to stop by itself."""
    if not scheduler.abandoned.pending():
        _log_pause("didn't stop by itself in time and is cancelled", asked_at)


def _log_pause(how: str, asked_at: float) -> None:
    logger.info("[ASR] Asked to pause, the worker %s (%.2f s)", how, time.monotonic() - asked_at)


def _pause(segments, consume: dict, *, spans: list | None, results: list, info, call: dict, path: str, tail: bool) -> list:
    """Release the worker, wait out the pause, and say what is left to decode.

    Empty when the pause came after the last clip's last segment: what is past it is audio
    the clips excluded, and decoding it would invent speech into that silence.
    """
    _close(segments)
    scheduler.abandoned.check()
    logger.info("[ASR] Paused after %d segment(s); the worker is released for the priority task", len(results))
    consume["preemption_check"]()
    remaining = _left(spans, results, info, path, call=call, tail=tail)
    if remaining:
        logger.info("[ASR] Resuming: %d %s left to decode", len(remaining), "slice" if tail else "clip(s)")
    else:
        logger.info("[ASR] Resuming with nothing left to decode")
    return remaining


def _close(segments) -> None:
    """Abandon the stream: the channel cancels the worker-side decode and frees the lock."""
    close = getattr(segments, "close", None)
    if close:
        close()


def _decoded_so_far(clips: list | None, remaining: list | None) -> list | None:
    """The spans the last call was asked for: the original clips until a pause narrowed them."""
    return clips if remaining is None else remaining


def _options(call: dict, remaining: list | None) -> dict:
    """The call for what is left: the original one on the first pass -- it already carries its
    clips, so merging them again would only log the decode twice -- and the remainder after.
    The rest of a whole-file call with the VAD on is what that VAD would have left, and says so."""
    if remaining is None:
        return call
    whole = bool(call.get("vad_filter")) and not call.get("clip_timestamps")
    said = {fw_flat_redecode.ONLY_SILENCE_BETWEEN: True} if whole else {}
    return {**call, **speech_clips.decode_options(remaining), **said}


def _left(spans: list | None, results: list, info, processed_path: str, *, call: dict, tail: bool) -> list:
    """What the next pass decodes. With ``tail`` (an engine that ignores clips) it is one span
    from the last consumed segment's end to the end of the file, decoded as a slice with the
    call's own VAD setting, so nothing is scanned here; otherwise the remaining clips."""
    if tail:
        return resume_tail.remaining(_last_end(results), _duration(info))
    vad_filter = bool(call.get("vad_filter"))
    return _remaining(spans, results, info, processed_path, vad_filter=vad_filter, extra=call.get(extra_speech.KEY) or [])


def _last_end(results: list) -> float:
    return max((float(seg["end"]) for seg in results), default=0.0)


def _duration(info) -> float:
    return float(getattr(info, "duration", 0.0) or 0.0)


def _remaining(clips: list | None, results: list, info, processed_path: str, *, vad_filter: bool, extra: list = ()) -> list:
    """What is still undecoded after ``results``: clips past the last consumed segment.

    A whole-file call has no clips to trim. With ``vad_filter`` on, the remainder is scanned
    with the decode VAD's own settings -- the same speech the call would have compacted --
    and decoded as clips from the pause point on, joined with any extra speech regions the call
    carried (extra_speech: SUNG_LINES_RECOVER's sung seconds); with it off the caller asked for every
    sample decoded, so the remainder is one clip to the end of the file. Empty when nothing
    is left, and the caller returns then: an empty seek list must never reach the decoder,
    which reads it as the whole file.
    """
    last_end = _last_end(results)
    duration = _duration(info)
    if clips is not None:
        spans = clips
    elif vad_filter:
        spans = extra_speech.joined(_speech_after(processed_path, last_end, duration), _padded(extra, duration))
    else:
        spans = [{"start": last_end, "end": duration}]
    return _after(spans, last_end)


def _padded(extra, duration: float) -> list:
    """The call's extra speech regions padded like the decode VAD's speech."""
    return extra_speech.padded(list(extra), config.VAD_SPEECH_PAD_MS / 1000.0, duration) if extra else []


def _after(spans: list, last_end: float) -> list:
    """The spans past ``last_end``, the one straddling it trimmed to start there."""
    return [{"start": max(float(c["start"]), last_end), "end": float(c["end"])} for c in spans if float(c["end"]) > last_end]


def _speech_after(processed_path: str, start: float, duration: float) -> list:
    """The decode VAD's speech regions from ``start`` to the end of the file, padded.

    All of it when the scan itself fails: no regions would end the decode at the pause.
    """
    try:
        regions = vad.get_speech_timestamps_from_path(
            processed_path,
            vad_threshold.current(),
            min_silence_duration_ms=config.VAD_MIN_SILENCE_DURATION_MS,
            speech_pad_ms=config.VAD_SPEECH_PAD_MS,
            start_offset=start,
            duration=max(duration - start, 0.0) or None,
            strict=True,
        )
    except vad.SpeechScanError as e:
        logger.warning("[ASR] The speech scan failed on resuming at %.2fs, decoding the rest of the file: %s", start, e)
        return [{"start": start, "end": duration}]
    return [{"start": float(r["start"]), "end": float(r["end"])} for r in regions]
