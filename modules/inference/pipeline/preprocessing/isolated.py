"""Parent-side proxy presenting an out-of-process preprocessor as a normal one.

``IsolatedPreprocessor`` implements the surface ``PreprocessingManager`` exposes to the
rest of the app -- ``preprocess_audio``, ``offload``, ``unload_model``, the ``separator``
probe used by telemetry and metrics, and the unit/device properties -- so the runtime
cannot tell the difference while UVR actually runs in its own process.

Channels are keyed by **device type**, not unit: all Intel units share one worker. Only a
second NVIDIA card has one of its own (``worker_runtime.worker_name``). That keeps the resident UVR model count identical to the in-process
design while letting different vendors' execution providers live in different processes,
which is the whole point -- an OpenVINO GPU context and a CUDA context cannot coexist in
one interpreter.
"""

import contextlib
import logging
import os
import re
import threading
from collections.abc import Generator
from typing import Any, Optional

from modules.core import config, config_paths, job_temp, utils
from modules.inference import scheduler
from modules.inference.engines import worker_channel, worker_runtime
from modules.inference.pipeline import preprocessing_worker
from modules.inference.pipeline.preprocessing import finished_pieces, helpers, stems

logger = logging.getLogger(__name__)


_CHANNELS: dict[str, worker_channel.WorkerChannel] = {}

#: Guards the cache-miss path below. "One channel per device type" is the invariant the
#: whole module rests on -- two channels means two worker processes holding two copies of
#: the UVR model on one device, and shutdown_all() only ever sees the one left in the dict.
_CHANNELS_LOCK = threading.Lock()


#: Deadline for one UVR RPC. Without it WorkerChannel defaults to 0.0 -- no deadline at all
#: -- so a separator wedged in the vendor runtime held the channel lock forever and every
#: later request on that device queued behind it. That is the same wedge the ASR channel was
#: given a deadline for; this path had simply not been given one. Generous, because a
#: 20-minute source separates for minutes of real work on a slow device, and killing a slow
#: but healthy separation is worse than the hang it prevents.
_CALL_TIMEOUT_SEC = config_paths.float_env("UVR_WORKER_CALL_TIMEOUT_SEC", 1800.0, minimum=0.0)


#: The worker died, or the machine has no memory or no process left to start one.
_LOST = (worker_channel.WorkerError, OSError)


class _Channel(worker_channel.WorkerChannel):
    """An isolation worker's channel. A language question isolates too, also when the films' isolation is off."""

    out_of_memory_tip = ", or turn vocal isolation off (ENABLE_VOCAL_SEPARATION for films, ENABLE_LD_PREPROCESSING for language detection)"


def channel_for(device_type: str) -> worker_channel.WorkerChannel:
    """Return (creating on first use) the single channel for ``device_type``."""
    channel = _CHANNELS.get(device_type)
    if channel is not None:
        return channel
    with _CHANNELS_LOCK:
        # Re-checked under the lock: two tasks starting together on the same device both
        # saw None and both constructed a channel, and the loser's worker was orphaned --
        # still running, still holding device memory, unreachable and never shut down.
        channel = _CHANNELS.get(device_type)
        if channel is None:
            slug = str(device_type).lower().replace(".", "_")
            channel = _Channel(
                preprocessing_worker.worker_main,
                name=f"uvr-{slug}-worker",
                log_tag=f"UVR {device_type} worker",
                call_timeout_sec=_CALL_TIMEOUT_SEC,
            )
            _CHANNELS[device_type] = channel
    return channel


#: How many films isolate now. One may need its worker several times, with the lock free in between.
_FILMS = {"isolating": 0}
_FILMS_LOCK = threading.Lock()


@contextlib.contextmanager
def film_isolates() -> Generator[None, None, None]:
    """While a film isolates, no other film's decode ends the worker."""
    with _FILMS_LOCK:
        _FILMS["isolating"] += 1
    try:
        yield
    finally:
        with _FILMS_LOCK:
            _FILMS["isolating"] -= 1


def make_room_for(decoder: Any) -> None:
    """Before the film is read and decoded on the processor: end the isolation worker that runs there too, if nobody uses it.

    It keeps about 3 GB until the server is idle, also after the 30 seconds of a language question, and the decode needs up to
    3.7 GB when it goes on after one. Both didn't fit into 6 GB, and the system killed one of them. The next isolation starts a
    new worker, which takes seconds. On a card the worker stays: there it holds the card's memory.
    """
    if str(getattr(decoder, "device", None)).upper() != "CPU":
        return
    with _FILMS_LOCK:
        if not _FILMS["isolating"]:
            _end_if_free(_CHANNELS.get("CPU"))


def _end_if_free(channel: Optional[worker_channel.WorkerChannel]) -> None:
    if channel is None:
        return
    ran = channel.is_running()
    channel.end_if_free()  # also one that has died, for its warning
    if ran and not channel.is_running():
        logger.info("[Isolated] Ended the UVR CPU worker: the decode needs the memory")


def shutdown_all() -> None:
    """Terminate every preprocessing worker, returning the device memory UVR held."""
    # Snapshot (tuple) rather than live iteration: another thread may register a channel meanwhile.
    for device_type, channel in tuple(_CHANNELS.items()):
        logger.info("[Isolated] Shutting down UVR %s worker", device_type)
        channel.shutdown()


def apply_worker_progress(event: dict) -> None:
    """Apply a ``progress`` event from the UVR worker to this request's task (we're on its thread).

    Any other event (a ``tick``) carries nothing to apply.
    """
    if event.get("event") != "progress":
        return
    if event.get("metadata"):
        scheduler.update_task_metadata(**event["metadata"])
    if "progress" in event or "stage" in event:
        scheduler.update_task_progress(event.get("progress"), event.get("stage"))


def _without_leftovers(stream: Generator[dict, None, None], audio_path: str) -> Generator[dict, None, None]:
    """The worker's events. Without a result the files it told of go: it removes them itself, but not when it's killed, nor when a
    pause ends the stream while the result is on its way. ``audio_path`` never goes, the job needs it again. A caller that gives
    the worker up throws its error in here.

    Its copy of a two-hour film is 1.3 GB, in memory where the temp folder is a RAM disk, as in the shipped compose.
    """
    files: set[str] = set()
    event: dict = {}
    try:
        for event in stream:
            files.update(event.get("files", ()))
            yield event
    except worker_channel.WorkerError:
        stream.close()  # one that hangs is ended here, and writes nothing after its files are gone
        for path in files | {audio_path}:
            _remove_half_voice(path)
        raise
    finally:
        stream.close()
        if event.get("event") != "result":
            _remove(files, audio_path)


def _remove(files: set[str], audio_path: str) -> None:
    for path in files:
        if path != audio_path:
            utils.secure_remove(path)


def _remove_half_voice(source: str) -> None:
    """Remove the voice a killed worker was writing. Until it's whole, audio-separator gives it a hidden name: a dot, the
    name of the file it reads, with one underscore for several, and the voice. No other job reads a file of that name.
    """
    hidden = _one_underscore(f".{os.path.splitext(os.path.basename(source))[0]}_(")
    for folder in helpers.candidate_output_dirs():
        with contextlib.suppress(OSError):
            for name in os.listdir(folder):
                if _one_underscore(name).startswith(hidden):
                    utils.secure_remove(os.path.join(folder, name))


def _one_underscore(name: str) -> str:
    return re.sub("_+", "_", name)


class _SeparatorProbe:
    """Stands in for the real ``Separator`` for the two things callers ask of it.

    telemetry checks ``is not None`` and metrics reads ``onnx_execution_provider``; the
    real object lives in the worker and is not picklable, so this carries the answers.
    """

    def __init__(self, providers: list[str]) -> None:
        self.onnx_execution_provider = providers

    def __bool__(self) -> bool:
        return True

    def providers(self) -> list[str]:
        """The ONNX execution providers the worker's real separator reported."""
        return list(self.onnx_execution_provider)


class IsolatedPreprocessor:
    """Runs UVR in a worker process, presenting the in-process manager interface."""

    #: A yield inside the separation stream must not block: the stream holds the worker
    #: channel, and a priority task that asked for the pause may need this same worker
    #: for its own montage. The pipeline abandons the stream instead (resumable_decode).
    yield_may_block = False

    def __init__(self, assigned_unit: Optional[dict] = None) -> None:
        self._unit = assigned_unit
        self._device_id = assigned_unit["id"] if assigned_unit else "CPU"
        self._device_type = assigned_unit["type"] if assigned_unit else "CPU"
        self._channel = channel_for(worker_runtime.worker_name(self._device_type, assigned_unit or {}))
        self._handle: Optional[str] = None
        #: Snapshot of the worker's model state; see the `separator` property for why
        #: this is cached rather than fetched on demand.
        self._state_cache: dict[str, Any] = {"loaded": False, "providers": []}

    # --- properties the runtime reads ------------------------------------------

    @property
    def unit(self):
        """The hardware unit this preprocessor was created for, or None."""
        return self._unit

    @property
    def device_id(self):
        """The unit's device id, as the scheduler and the logs name it."""
        return self._device_id

    @property
    def device_type(self):
        """The unit's device family (CUDA, GPU, NPU, CPU)."""
        return self._device_type

    @property
    def lock(self):
        """The worker channel's lock, presented as the in-process manager's ``lock``.

        metrics_discovery calls ``pm.lock.locked()`` to decide whether an accelerator is
        busy with vocal separation. IsolatedPreprocessor had no ``lock`` at all, so that
        call raised AttributeError, was swallowed by the guard around it, and every
        isolated UVR run reported the device as idle -- the Intel utilization
        charts sat at 0% for the whole of a separation, which reads as "the accelerator is
        not being used", the single most misleading thing this dashboard can say.

        The channel holds this lock for the entire duration of a separation stream, so its
        state answers exactly the question metrics is asking. Returned as the lock object
        rather than a boolean to keep the in-process interface -- callers use `.locked()`.
        """
        return self._channel.lock

    @property
    def separator(self):
        """Whether a UVR model is resident in the worker, plus its providers.

        Answered from a cached snapshot rather than an RPC. Telemetry polls this once a
        second for the dashboard, while the channel lock is held for the whole duration
        of a separation stream -- querying the worker here made every poll block until
        separation finished, stalling the dashboard for the entire job.

        Returns None when nothing is loaded, so ``if preprocessor.separator`` keeps
        meaning "UVR is using memory", exactly as it did in-process.
        """
        if not self._state_cache.get("loaded") or not self._channel.is_running():
            return None
        return _SeparatorProbe(self._state_cache.get("providers", []))

    def refresh_state(self) -> None:
        """Pull the worker's model state into the cache. Never call while streaming."""
        if self._handle is None:
            self._state_cache = {"loaded": False, "providers": []}
            return
        try:
            self._state_cache = self._channel.call("state", handle=self._handle)
        except _LOST:
            self._state_cache = {"loaded": False, "providers": []}

    # --- work -------------------------------------------------------------------

    def _worker_env(self) -> dict[str, str]:
        """Vendor isolation plus the preprocessing settings the parent already resolved.

        WHISPER_WORKER_CONTEXT stops the worker re-probing hardware; without it the
        ctranslate2 CUDA probe run during config import maps the NVIDIA driver into an
        Intel-only UVR worker, which is exactly the isolation this class exists to give.
        """
        env = dict(worker_runtime.ISOLATION_ENV.get(self._device_type, {}))
        env["ASR_PREPROCESS_DEVICE"] = str(self._device_type)
        # NOTE: WHISPER_WORKER_CONTEXT is deliberately NOT set for OpenVINO targets.
        # Skipping hardware detection also skips the OpenVINO initialisation the ONNX
        # Runtime OpenVINO provider depends on, and creating a GPU session without it
        # segfaults the worker. Non-OpenVINO vendors keep the cheaper skip.
        if self._device_type not in ("GPU", "NPU"):
            env["WHISPER_WORKER_CONTEXT"] = "1"
        return env

    def _ensure_loaded(self) -> str:
        """Create the worker-side manager, reloading transparently after a crash."""
        try:
            self._handle = self._channel.call("load", **self._load_request())
        except worker_channel.WorkerTimeoutError as exc:  # no hanging separation: the worker may still wait for a dropped one
            raise worker_channel.WorkerError(str(exc)) from exc
        return self._handle

    def _load_request(self) -> dict[str, Any]:
        unit = self._unit or {"id": self._device_id, "type": self._device_type, "name": self._device_id}
        return worker_runtime.on_own_card(unit, self._worker_env())

    def preprocess_audio(self, audio_path, force=False, yield_cb=None, stage="Vocal Separation"):
        """Separate vocals in the worker, retrying once if the worker dies, and giving ``audio_path`` back if that one dies too.

        Intel's OpenVINO GPU execution provider can take the worker down with a SIGSEGV
        during separation -- a native crash in the vendor runtime, not something Python
        can prevent. A fresh worker then separates the same audio successfully, so one
        retry turns a hard 500 into a slower success. This is the crash containment
        isolation exists for: in-process, the same fault killed the whole service, which
        is why cross-vendor preprocessing used to be disabled outright.

        A second loss is mostly Linux, which kills a big process when memory runs out. The original sound can still be
        transcribed, so the job goes on with that, as after a separation that failed in the worker.

        Only worker death is retried. A failure the worker reports as an error is a real
        problem and propagates unchanged -- which is what WorkerReportedError, caught and
        re-raised first below, exists to express: previously both arrived as WorkerError
        and a reported failure was silently run a second time. A separation that hung would
        only wait out the whole limit once more.
        """
        try:
            return self._separate_once(audio_path, force, yield_cb, stage)
        except worker_channel.WorkerReportedError:
            raise
        except _LOST as exc:
            self._prepare_second_try(exc)
        stems.clear_cpu_fallback(stage)
        try:
            # The retry starts from the beginning; the bar holds where it was until the retry passes it.
            return self._separate_once(audio_path, force, yield_cb, stage)
        except worker_channel.WorkerReportedError:
            raise
        except _LOST as exc:
            self._forget_worker()  # else the offload after the job starts a worker only to ask it
            scheduler.abandoned.check()  # a stop can end the worker too, and a job nobody waits for has no skip to report
            stems.note_isolation_skipped(audio_path, f"separation failed twice: {exc}")
            return audio_path

    def _prepare_second_try(self, exc: Exception) -> None:
        """After a separation that hung there is none, so its error goes on."""
        self._forget_worker()
        if isinstance(exc, worker_channel.WorkerTimeoutError):
            raise exc
        logger.warning("[Isolated] UVR %s worker died or didn't start (%s); retrying once on a fresh worker.", self._device_type, exc)

    def _forget_worker(self) -> None:
        """The worker died, and its models with it."""
        self._handle = None
        self._state_cache = {"loaded": False, "providers": []}

    def _separate_once(self, audio_path, force, yield_cb, stage):
        """One separation attempt against the current worker."""
        handle = self._ensure_loaded()
        result_path, state = audio_path, None
        job_dir = job_temp.task_dir(config.PERSISTENT_DIR)  # the worker has no task of its own to name one by
        request = {"handle": handle, "audio_path": audio_path, "force": force, "stage": stage, "job_dir": job_dir}
        request["load"] = self._load_request()  # another unit's job can lose the worker that loaded it before this one's turn
        request.update(finished_pieces.for_worker(job_dir))
        stream = _without_leftovers(self._channel.stream("separate", **request), audio_path)
        try:
            for event in stream:
                if event.get("event") == "result":
                    result_path, state = event.get("path") or audio_path, event.get("state")
                    # The worker skipped isolation and logged why: carry the reason to this request's thread.
                    utils.THREAD_CONTEXT.isolation_skip_reason = event.get("skipped")
                    break
                self._stop_if_stuck(stream, event)
                apply_worker_progress(event)
                if yield_cb:
                    yield_cb()
        finally:
            stream.close()
        self._keep_state(state)
        return result_path

    def _keep_state(self, told: Optional[dict[str, Any]]) -> None:
        """The state as the result ``told`` it. Asking for it would wait for another unit's film that isolates in this worker by now."""
        if told:
            self._state_cache = told
        else:
            self.refresh_state()

    def _stop_if_stuck(self, stream: Generator[dict, None, None], event: dict) -> None:
        """End the worker when the separation hasn't got further for the whole limit: its ticks only say that the process lives.

        Held up by an earlier, dropped separation, this one is tried again on a fresh worker.
        """
        if not 0 < _CALL_TIMEOUT_SEC < event.get("idle", 0.0):
            return
        self._channel.retire_after_stream()
        error = worker_channel.WorkerError if event["held_up"] else worker_channel.WorkerTimeoutError
        stream.throw(error(f"UVR {self._device_type} worker got no further for {_CALL_TIMEOUT_SEC:.0f}s"))

    def offload(self) -> None:
        """Ask the worker to release the UVR model's device memory, keeping the process."""
        if self._handle is None or not self._channel.is_running():
            return
        try:
            self._channel.call("offload", handle=self._handle)
        except _LOST as exc:
            logger.info("[Isolated] UVR offload skipped for %s: %s", self._device_id, exc)

    def unload_model(self) -> None:
        """Drop the worker's UVR model, leaving the process up for other units."""
        if self._handle is None:
            return
        try:
            if self._channel.is_running():  # else the question starts a worker that has nothing to drop
                self._channel.call("unload", handle=self._handle)
        except _LOST as exc:
            # A dead worker already released everything this call would have freed.
            logger.info("[Isolated] UVR unload skipped for %s: %s", self._device_id, exc)
        finally:
            self._handle = None
            self._state_cache = {"loaded": False, "providers": []}
