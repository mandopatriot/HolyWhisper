"""Parent-side proxy presenting an out-of-process engine as a normal engine.

``IsolatedEngine`` satisfies :class:`BaseASREngine`, so the scheduler, model pool and
transcription pipeline treat it exactly like an in-process engine while the model
actually lives in a worker owned by :mod:`worker_channel`.

Channels are keyed by *engine type*, not hardware unit: one Intel worker holds every Intel
unit's model. Only a second NVIDIA card has a worker of its own (``worker_runtime.worker_name``).
That keeps the resident-model count identical to the in-process design -- isolation moves
the models, it does not copy them -- while still letting mutually exclusive runtimes (CUDA
vs OpenVINO) coexist in one deployment.
"""

import importlib
import logging
import threading
from collections.abc import Iterator
from typing import Any, Optional

from modules.core import config_paths
from modules.inference.engines import inference_worker, worker_channel, worker_recycle, worker_runtime
from modules.inference.engines.base import BaseASREngine, InferenceInfo, SegmentWrapper
from modules.inference.pipeline import speech_starts

logger = logging.getLogger(__name__)


#: A finite deadline for one worker call. Without it a call that never returns holds the
#: channel lock forever -- and because a channel is shared by every unit of that engine
#: type, that wedges the OTHER units too, while the scheduler goes on dispatching to them
#: because it sees free hardware and knows nothing about the lock.
#:
#: Observed on the Intel NUC (2026-09-06): INTEL-WHISPER serving a GPU unit and an NPU unit
#: through one channel logged "Blocked on lock for >5.0s during generation" and then nothing
#: for 2h40m, with 2 tasks active and 9 queued behind them at exactly the client's own
#: 15-minute timeout. WorkerChannel's default is 0.0, which it reads as "no deadline", and
#: this call site passed nothing.
#:
#: On expiry the channel shuts the worker down and the next call respawns it, so a hung
#: generate() costs one failed request instead of the whole service.
_CALL_TIMEOUT_SEC = config_paths.float_env("ASR_WORKER_CALL_TIMEOUT_SEC", 1800.0)

_CHANNELS: dict[str, worker_channel.WorkerChannel] = {}

# Serialises the cache-miss path. Two units of the same engine type initialising together
# each built a channel, and the loser's was overwritten in the dict while still owning a
# spawned worker process -- orphaned for the life of the service, holding whatever device
# memory its model had loaded. The same race the shared preprocessor pool had.
_CHANNELS_LOCK = threading.Lock()


def channel_for(engine_type: str) -> worker_channel.WorkerChannel:
    """Return (creating on first use) the single channel for ``engine_type``."""
    channel = _CHANNELS.get(engine_type)
    if channel is not None:
        return channel
    with _CHANNELS_LOCK:
        # Re-checked under the lock: another caller may have finished building this key
        # while this one waited, and replacing its entry would strand a live worker.
        channel = _CHANNELS.get(engine_type)
        if channel is None:
            slug = engine_type.lower().replace("-", "_")
            channel = worker_channel.WorkerChannel(
                inference_worker.worker_main,
                name=f"{slug}-worker",
                log_tag=f"{engine_type} worker",
                call_timeout_sec=_CALL_TIMEOUT_SEC,
            )
            _CHANNELS[engine_type] = channel
    return channel


def active_channels() -> dict[str, worker_channel.WorkerChannel]:
    """Every channel created so far, for lifecycle callers (idle purge, shutdown)."""
    return dict(_CHANNELS)


def shutdown_all() -> None:
    """Terminate every worker, reclaiming all device memory they hold.

    This is the reclamation the in-process path cannot achieve: killing the process
    returns the CUDA/OpenVINO context's device memory to the OS outright.
    """
    # Snapshot (tuple) rather than live iteration: another thread may register a channel meanwhile.
    for engine_type, channel in tuple(_CHANNELS.items()):
        logger.info("[Isolated] Shutting down %s worker", engine_type)
        channel.shutdown()


class IsolatedEngine(BaseASREngine):
    """Runs a real engine in a worker process, presenting the in-process interface."""

    #: Marks this class as an out-of-process engine proxy, so a caller can recognise one
    #: without importing it. language_detection_core needs that answer and sits on the
    #: other side of an import cycle; a class attribute crosses it where an import cannot.
    #: Read off the *type*, never the instance -- a MagicMock invents any attribute asked
    #: of an instance and would claim to be a proxy.
    IS_ISOLATED_ENGINE = True

    def __init__(self, engine_type: str, model_id: str, unit: dict) -> None:
        self.engine_type = engine_type
        self.model_id = model_id
        self.unit = unit
        # Through importlib for the reason _worker_env gives: a module-level import of
        # modules.core here closes an import cycle at load.
        registry = importlib.import_module("modules.core.engine_registry")
        worker_key = worker_runtime.worker_name(registry.worker_key(engine_type, unit.get("type", "")), unit)
        self._channel = channel_for(worker_key)
        self._recycle = worker_recycle.policy_for(worker_key, engine_type)
        self.handle, self._generation = self._load()
        #: The device the worker's engine actually settled on. Read once per load rather
        #: than per call: execution_status prefers a loaded engine's own answer over a
        #: prediction, and without this attribute the proxy had none to give -- so with
        #: isolation on, which is the default, the dashboard's ASR chip was always a
        #: configuration guess. That is precisely the case the chip exists to catch: an
        #: NPU engine that fell back to the CPU still read as "NPU, accelerated".
        self.device = self._worker_device()

    def _worker_device(self) -> Optional[str]:
        """Ask the worker what device its engine reports, tolerating a worker that cannot say."""
        try:
            return self._channel.call("engine_device", handle=self.handle)
        except worker_channel.WorkerError as exc:
            # Never fatal: this is reporting metadata, and an engine that loaded fine must
            # not be failed over a status field. execution_status falls back to prediction.
            logger.debug("[Isolated] %s worker could not report its device: %s", self.engine_type, exc)
            return None

    def _worker_env(self) -> dict[str, str]:
        """Environment the worker starts from: vendor isolation plus resolved settings.

        The worker skips hardware detection (WHISPER_WORKER_CONTEXT), so anything the
        parent derived from probing has to be handed over explicitly. COMPUTE_TYPE
        especially: a worker that re-detected as CPU would quietly load a CUDA model as
        int8 instead of the float16 the parent resolved.
        """
        # importlib, not a deferred `from ... import`: the import must stay inside the
        # function to avoid an import cycle at module load, and a function-level import
        # statement needs two inline suppressions (ruff PLC0415, pylint
        # import-outside-toplevel) that this repository bans. A call is not an import
        # statement, so neither linter has anything to say about it.
        config = importlib.import_module("modules.core.config")

        env = dict(worker_runtime.ISOLATION_ENV.get(self.unit.get("type", ""), {}))
        env["WHISPER_WORKER_CONTEXT"] = "1"
        env["ASR_ENGINE"] = self.engine_type
        # The engine is dictated to the worker but the device was not, so the worker
        # re-detected hardware and could disagree with the unit it serves -- emitting
        # "INTEL-WHISPER requested but no Intel GPU/NPU available. Falling back to
        # FASTER-WHISPER" while faithfully running the Intel engine the parent handed it.
        # The device it serves is not a thing for it to work out; it is a given.
        unit_type = self.unit.get("type", "")
        if unit_type:
            env["ASR_DEVICE"] = unit_type
        env["ASR_COMPUTE_TYPE"] = str(getattr(config, "COMPUTE_TYPE", "AUTO"))
        return env

    def _load(self) -> tuple[str, int]:
        return self._channel.call_with_generation(
            "load_model",
            engine_type=self.engine_type,
            model_id=self.model_id,
            **worker_runtime.on_own_card(self.unit, self._worker_env()),
        )

    def _ensure_loaded(self) -> None:
        """Reload if the worker restarted since this engine's model was loaded.

        A crash and respawn leaves the handle pointing at a pool that no longer exists;
        reloading transparently is what turns a worker death into a slow request rather
        than a failed one.
        """
        if self._generation == self._channel.generation():
            return
        logger.info("[Isolated] %s worker restarted; reloading model for %s", self.engine_type, self.unit["id"])
        self.handle, self._generation = self._load()
        # Refreshed on reload: a respawned worker may settle on a different device -- an NPU
        # that failed warmup last time can succeed now, or the reverse -- and a stale value
        # would report the previous worker's answer as this one's.
        self.device = self._worker_device()

    def load_again_if_ended(self) -> None:
        """Reload before a job begins when the worker ended since. A worker that is busy with another unit's job hasn't,
        and asking it would wait for that whole job."""
        if not self._channel.lock.locked():
            self._ensure_loaded()

    def transcribe(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        **kwargs: Any,
    ) -> tuple[Iterator[SegmentWrapper], InferenceInfo]:
        """Start a streaming transcription and return ``(segments, info)``.

        ``info`` arrives as the stream's first event, so the caller gets it before
        consuming segments -- matching the in-process contract. The returned generator
        owns the worker for its lifetime; abandoning it early (which cooperative
        preemption does routinely) cancels the worker-side decode.
        """
        self._ensure_loaded()
        params = {
            "language": language,
            "task": task,
            "initial_prompt": initial_prompt,
            "vad_filter": vad_filter,
            "word_timestamps": word_timestamps,
            **kwargs,
        }
        if not (word_timestamps and self.engine_type == worker_recycle.ENGINE):
            stream = self._stream("transcribe", audio_path=audio_path, params=params)
            info = self._read_leading_info(stream)
            return self._iter_segments(stream, word_timestamps, info), info
        try:
            stream = self._stream("transcribe", audio_path=audio_path, params=params)
            info = self._read_leading_info(stream)
        except worker_channel.WorkerError as exc:
            if not _crashed(exc):
                raise
            self._log_phrase_retry(exc)
            return self._phrases_only(audio_path, params)
        return self._with_phrase_fallback(self._iter_segments(stream, True, info), audio_path, params), info

    def pause_before_next_piece(self) -> bool:
        """Ask the worker to end the stream once a piece's lines are sent. False for an engine that hands over line by line."""
        if self.engine_type != "INTEL-WHISPER":
            return False
        self._channel.cancel_in_stream("pause")
        return True

    def next_segment_is_ready(self, wait_sec: float) -> bool:
        """Whether the running stream has more to read within ``wait_sec``."""
        return self._channel.next_is_ready(wait_sec)

    def stopped_early(self) -> bool:
        """Whether the last stream ended because of a pause, with more left to decode."""
        return self._channel.stopped_early()

    def _with_phrase_fallback(
        self, segments: Iterator[SegmentWrapper], audio_path: str, params: dict[str, Any]
    ) -> Iterator[SegmentWrapper]:
        """``segments``, or, if the worker dies before the first one, the request again without word timestamps.

        OpenVINO GenAI's word-timestamp pass can crash the worker natively on some audio
        (intel_window_pad covers the one cause found so far). Phrase timings beat an HTTP
        500, so a crash before anything was returned retries the request once with word
        timestamps off (transcribe covers a crash before the info event the same way). A
        crash after segments were returned is raised: the caller already has part of the
        transcript, and resumable_decode resumes it from the last kept segment with word
        timestamps off for a while. A timeout or an error the worker reported is never retried.
        """
        started = False
        try:
            for segment in segments:
                started = True
                yield segment
        except worker_channel.WorkerError as exc:
            if started or not _crashed(exc):
                raise
            self._log_phrase_retry(exc)
            yield from self._phrases_only(audio_path, params)[0]

    def _log_phrase_retry(self, exc: Exception) -> None:
        logger.warning(
            "[Isolated] %s worker died on a word-timestamp request (%s); retrying it once without word timestamps.", self.engine_type, exc
        )

    def _phrases_only(self, audio_path: str, params: dict[str, Any]) -> tuple[Iterator[SegmentWrapper], InferenceInfo]:
        """The request again, word timestamps off: ``(segments, info)`` from a reloaded worker."""
        self._ensure_loaded()
        stream = self._stream("transcribe", audio_path=audio_path, params={**params, "word_timestamps": False})
        info = self._read_leading_info(stream)
        return self._iter_segments(stream, False, info), info

    def _stream(self, cmd: str, **args: Any) -> Iterator[dict[str, Any]]:
        """``channel.stream(cmd)`` on this engine's handle, reloading once if the worker was recycled.

        Another unit can recycle the shared worker (worker_recycle) between _ensure_loaded and
        the stream's start, leaving a handle the new worker never loaded; its first event is
        then a refusal. If the generation moved meanwhile, reload and start again, as for any
        other worker restart. Closing this generator closes the channel stream.
        """
        stream, first = self._first_event(cmd, args)
        try:
            if first is not None:
                yield first
                yield from stream
        finally:
            stream.close()

    def _first_event(self, cmd: str, args: dict[str, Any]) -> tuple[Iterator[dict[str, Any]], Optional[dict[str, Any]]]:
        try:
            return self._opened(cmd, args)
        except worker_channel.WorkerReportedError:
            if self._generation == self._channel.generation():
                raise
        self._ensure_loaded()
        return self._opened(cmd, args)

    def _opened(self, cmd: str, args: dict[str, Any]) -> tuple[Iterator[dict[str, Any]], Optional[dict[str, Any]]]:
        stream = self._channel.stream(cmd, handle=self.handle, **args)
        return stream, next(stream, None)

    def _read_leading_info(self, stream: Iterator[dict]) -> InferenceInfo:
        for event in stream:
            if event.get("event") == "info":
                speech_starts.note(event.get("speech_starts"))
                return _info_from_dict(event["info"])
            break
        stream.close()
        raise worker_channel.WorkerError(f"{self.engine_type} worker sent no info event")

    def _iter_segments(
        self, stream: Iterator[dict], word_timestamps: bool = False, info: Optional[InferenceInfo] = None
    ) -> Iterator[SegmentWrapper]:
        # try/finally, because callers routinely stop early: a cancelled task, an HTTP client
        # that disconnects, or any exception mid-transcription abandons this generator. Without
        # the finally the stream was never closed on those paths, so the worker kept producing
        # segments into a pipe nobody would read and the channel lock stayed held until the
        # call deadline expired.
        try:
            for event in stream:
                if event.get("event") == "segment":
                    yield _segment_from_dict(event["segment"])
                elif event.get("event") == "gpu_memory":
                    self._after_finished_request(event, word_timestamps)
                elif event.get("event") == "info":
                    _settle(info, event["info"])
        finally:
            stream.close()

    def _after_finished_request(self, reading: dict, word_timestamps: bool) -> None:
        """The worker finished a request and reported its GPU memory: recycle it if worker_recycle says so.

        Still inside the stream, so the channel retires the worker before releasing its lock;
        the next request finds a new generation and reloads (_ensure_loaded), on a worker
        holding none of the old one's GPU memory.
        """
        card = worker_recycle.Card(reading.get("card_mb"), bool(reading.get("card_integrated")))
        reason = self._recycle.after_request(reading.get("mb"), word_timestamps, self._generation, card)
        if reason is None:
            return
        logger.info("[Isolated] Recycling the %s worker: %s.", self.engine_type, reason)
        self._channel.retire_after_stream()

    def detect_language(self, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
        """Detect language for an audio *path*.

        Only paths are accepted: sending decoded samples would copy the audio across the
        pipe, and the pipeline's batch detection already runs entirely worker-side.
        """
        if not isinstance(audio, str):
            raise TypeError("IsolatedEngine.detect_language requires an audio path, not decoded samples")
        self._ensure_loaded()
        result = self._channel.call("detect_language", handle=self.handle, audio_path=audio)
        return result["language"], result["probability"], result["all_probs"]

    def detect_language_batch(self, audio_path: str, segment_count: int) -> Iterator[dict[str, Any]]:
        """Stream per-window detection results, decoded entirely inside the worker."""
        self._ensure_loaded()
        # Held and closed explicitly, exactly as _iter_segments does and for the same reason:
        # language detection is abandoned routinely (a cancelled task, a disconnected client),
        # and without the close the worker kept decoding windows into a pipe nobody would read
        # while the channel lock stayed held until the call deadline expired.
        stream = self._stream("detect_language_batch", audio_path=audio_path, segment_count=segment_count)
        try:
            for event in stream:
                if event.get("event") == "detection":
                    yield event
        finally:
            stream.close()

    def detect_language_regions(self, audio_path: str, regions: list) -> Iterator[dict[str, Any]]:
        """Stream one detection result per caller-supplied speech region.

        Closed explicitly for the same reason ``detect_language_batch`` is: a detection pass is
        abandoned routinely, and an unclosed stream leaves the worker decoding into a pipe
        nobody reads while the channel lock is held to the deadline.
        """
        self._ensure_loaded()
        stream = self._stream("detect_language_regions", audio_path=audio_path, regions=regions)
        try:
            for event in stream:
                if event.get("event") == "detection":
                    yield event
        finally:
            stream.close()

    def release_region_audio(self, audio_path: str) -> None:
        """Let the worker drop the samples it decoded for ``audio_path``'s region detection.

        Once per file, after its last chunk of regions: the samples are kept across chunks
        (and across a pause between them) on purpose, and released here so they do not
        outlive the request. By path, because the worker serves every unit of this engine
        type and another unit's file may be mid-detection. A dead worker has nothing left
        to release.
        """
        try:
            self._channel.call("release_region_audio", audio_path=audio_path)
        except worker_channel.WorkerError as exc:
            logger.info("[Isolated] Region audio release skipped for %s: %s", self.unit["id"], exc)

    def cancel(self) -> None:
        """Ask the worker to stop the in-flight stream (cooperative preemption)."""
        self._channel.cancel_in_stream()

    def unload(self) -> None:
        """Drop this unit's model in the worker, leaving the process up for other units."""
        try:
            self._channel.call("unload_model", handle=self.handle)
        except worker_channel.WorkerError as exc:
            # A dead worker has already released everything this call would have freed.
            logger.info("[Isolated] Unload skipped for %s: %s", self.unit["id"], exc)


def _crashed(exc: Exception) -> bool:
    """Whether a worker error means the worker died: not a reported failure, not a timeout."""
    return not isinstance(exc, (worker_channel.WorkerReportedError, worker_channel.WorkerTimeoutError))


def _settle(info: Optional[InferenceInfo], payload: dict[str, Any]) -> None:
    """The worker settled the language mid-stream: update the caller's info in place, as an
    in-process engine's own info object would be, so a resume pins the language in use."""
    if info is None:
        return
    settled = _info_from_dict(payload)
    info.language, info.language_probability = settled.language, settled.language_probability


def _info_from_dict(payload: dict[str, Any]) -> InferenceInfo:
    probs = payload.get("all_language_probs")
    return InferenceInfo(
        language=payload.get("language", "en"),
        language_probability=payload.get("language_probability", 0.0),
        duration=payload.get("duration", 0.0),
        all_language_probs=[tuple(item) for item in probs] if probs else None,
    )


def _segment_from_dict(payload: dict[str, Any]) -> SegmentWrapper:
    return SegmentWrapper(
        start=payload.get("start", 0.0),
        end=payload.get("end", 0.0),
        text=payload.get("text", ""),
        words=payload.get("words"),
        word_timing=payload.get("word_timing"),
    )
