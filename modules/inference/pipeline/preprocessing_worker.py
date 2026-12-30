"""Child-side host for out-of-process vocal separation.

**Why this module sits beside the preprocessing package rather than inside it.**
``spawn`` imports the module holding ``worker_main`` in the child, and importing a
submodule imports its package ``__init__`` first. ``preprocessing/__init__.py`` imports
``modules.core.config``, whose hardware detection probes CUDA -- so living inside the
package would load the NVIDIA driver into an Intel-only worker *before* :func:`_load`
could apply any isolation, which is exactly what was observed as a stray 194 MiB CUDA
context in the Intel UVR worker. ``modules/inference/engines/__init__.py`` is kept empty
for the same reason; this package cannot be, so the worker moved out instead.



UVR is the app's other accelerator consumer, and isolating it buys three things the
in-process path cannot:

* **Reclamation.** ONNX Runtime's CUDA provider held ~2.4 GB of VRAM in the API process
  on this codebase, and no in-process purge returns it. Killing the worker does.
* **Cross-vendor safety.** An OpenVINO GPU context and a CUDA context cannot share an
  interpreter (see ``modules/core/config.py``), which is why preprocessing was forced
  onto the ASR vendor. Separate processes lift that restriction, so an Intel iGPU can do
  UVR while CUDA does ASR.
* **Crash containment.** A native fault in a vendor execution provider kills a worker
  rather than the API.

Separation is cooperatively preemptible at chunk boundaries. That has to survive the
process boundary, so the work runs on a thread here while the request generator emits
heartbeats; the parent cancels between heartbeats and the thread's yield callback raises
at its next chunk. A plain request/response call would have silently dropped preemption.
"""

import contextlib
import gc
import importlib
import logging
import os
import threading
import time
from collections.abc import Iterator
from multiprocessing.connection import Connection
from typing import Any, Optional

from modules.inference.engines import worker_runtime

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

#: unit_id -> PreprocessingManager. Mirrors the pool the parent used to hold.
_MANAGERS: dict[str, Any] = {}

#: unit_id -> the thread and relay of a dropped separation that was still at work. It holds the manager's lock until its piece is done.
_LEFT_BEHIND: dict[str, tuple[threading.Thread, "ProgressRelay"]] = {}
#: How long the worker waits for a dropped separation's thread.
_JOIN_SEC = 30.0

#: How often the separation generator yields while work is in flight. Small enough that a
#: cancel is acted on promptly, large enough not to spam the pipe during a long job.
_HEARTBEAT_SEC = 0.2


class _Cancelled(Exception):
    """Raised inside the separation thread when the parent cancels."""


class ProgressRelay:
    """Collects the separation thread's progress updates for the parent to apply.

    Stands in for the scheduler on the separation thread (same two methods). This process has no
    entry for the request's task, so the updates travel back as ``progress`` events instead, and
    the parent applies them on the request's thread. Only the latest values are kept: a heartbeat
    carries the newest state, not every intermediate one.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, Any] = {}
        #: The files the separation tracks. The parent hears of each one, for when this process is killed.
        self.files: list[str] = []
        self._files_sent = 0
        self._last = time.monotonic()

    def beat(self) -> None:
        """The separation has got further, by a model call for instance."""
        self._last = time.monotonic()

    def tick(self, held_up: bool = False) -> dict[str, Any]:
        """A sign that the worker lives, with the seconds since the separation got further. ``held_up`` says it's an earlier one."""
        return {"event": "tick", "idle": time.monotonic() - self._last, "held_up": held_up}

    def update_task_progress(self, progress, stage=None) -> None:
        """Record the newest progress and stage. A stage-only update (progress None) keeps the last percentage."""
        self.beat()
        with self._lock:
            if progress is not None:
                self._pending["progress"] = progress
            if stage:
                self._pending["stage"] = stage

    def update_task_metadata(self, **kwargs) -> None:
        """Record metadata fields (current_position), merged with any not yet sent."""
        with self._lock:
            self._pending.setdefault("metadata", {}).update(kwargs)

    def only_file_left(self, path: Optional[str]) -> None:
        """The others are removed. The parent hears of the voice too, for when it stops listening just before the result."""
        with self._lock:
            self.files[:], self._files_sent = [path] if path else [], 0

    def take(self) -> Optional[dict[str, Any]]:
        """Return the pending updates and the new files as one ``progress`` event, or None when there are none."""
        with self._lock:
            pending, self._pending = self._pending, {}
            sent, self._files_sent = self._files_sent, len(self.files)
            if sent < self._files_sent:
                pending["files"] = self.files[sent:]
        return {"event": "progress", **pending} if pending else None


def _load(unit: dict, env: Optional[dict] = None) -> str:
    """Create the manager for ``unit``, applying device visibility first."""
    handle = unit["id"]
    if handle in _MANAGERS:
        return handle
    for key, value in (env or {}).items():
        os.environ[key] = value

    # Deferred until after env is applied, so the vendor runtime this worker is meant to
    # use is the only one its ONNX Runtime can see.
    # importlib rather than a function-level `import`: the deferral is required (see above)
    # and an import statement here would need ruff PLC0415 and pylint
    # import-outside-toplevel suppressions, which this repository bans.
    preprocessing = importlib.import_module("modules.inference.pipeline.preprocessing")

    logger.info("[PrepWorker] Creating preprocessor for %s", unit.get("name", handle))
    _MANAGERS[handle] = preprocessing.PreprocessingManager(unit)
    return handle


def _get(handle: str):
    manager = _MANAGERS.get(handle)
    if manager is None:
        raise KeyError(f"No preprocessor loaded for handle '{handle}'")
    return manager


def _unload(handle: str) -> bool:
    manager = _MANAGERS.pop(handle, None)
    if manager is None:
        return False
    manager.unload_model()
    return True


def _offload(handle: str) -> bool:
    manager = _MANAGERS.get(handle)
    if manager is None:
        return False
    manager.offload()
    return True


def _state(handle: str) -> dict[str, Any]:
    """Report what the parent's proxy needs to answer without another round trip."""
    manager = _MANAGERS.get(handle)
    separator = getattr(manager, "separator", None) if manager else None
    return {
        "loaded": separator is not None,
        "providers": list(getattr(separator, "onnx_execution_provider", []) or []),
    }


def remove_intermediates(tracked: list, keep: tuple) -> None:
    """Delete the files a separation tracked in this worker, except ``keep`` (the stem it returns, and its input).

    The parent tracks and removes the returned stem with the request; on an error or a cancel
    there is no stem to keep, so everything goes.
    """
    for path in tracked:
        if path and path not in keep:
            with contextlib.suppress(OSError):
                os.remove(path)


def _separate(
    handle: str,
    audio_path: str,
    force: bool = False,
    stage: str = "Vocal Separation",
    job_dir: Optional[str] = None,
    *,
    pieces: Optional[str] = None,
    load: Optional[dict[str, Any]] = None,
) -> Iterator[dict[str, Any]]:
    """Run separation on a thread, heartbeating so cancellation still works.

    ``job_dir`` is the request's own folder on persistent storage, removed with its task (job_temp).
    ``pieces`` names this start for the pieces it puts aside there (finished_pieces), None when they aren't kept.
    ``load`` is what _load takes, for a worker that has started since the request loaded ``handle``.

    Yields ``tick`` while the thread runs and finally ``result`` with the output path.
    Closing the generator (which the runtime does on cancel) sets the abort flag and
    joins the thread, so a cancelled request does not leave UVR running on the device.
    """
    manager = _get(_load(**load) if load else handle)
    abort = threading.Event()
    outcome: dict[str, Any] = {}
    relay = ProgressRelay()

    def _yield_cb():
        if abort.is_set():
            raise _Cancelled()

    def _run():
        # The files separation writes here (the 44.1 kHz stereo copy UVR reads) are tracked in
        # this process, where no request's cleanup ever sees them: they leaked one per isolated
        # request. Track them on the relay's list and remove them below.
        tracked, utils = relay.files, importlib.import_module("modules.core.utils")
        token = utils.REQUEST_TRACKED_FILES_VAR.set(tracked)
        utils.THREAD_CONTEXT.uvr_progress_sink = relay
        utils.THREAD_CONTEXT.job_temp_dir = job_dir
        utils.THREAD_CONTEXT.finished_pieces = pieces
        try:
            outcome["path"] = manager.preprocess_audio(audio_path, force=force, yield_cb=_yield_cb, stage=stage)
            outcome["skipped"] = importlib.import_module("modules.inference.pipeline.preprocessing.stems").take_isolation_skip()
        except _Cancelled:
            outcome["cancelled"] = True
        # Deliberately broad: this runs on the separation thread, and ANY escape would be
        # swallowed by the runtime and reported to the parent as a silent hang instead of an
        # error. `_ANY_EXCEPTION` avoids the ruff/pylint suppressions this repo bans.
        except _ANY_EXCEPTION as exc:
            outcome["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            remove_intermediates(tracked, keep=(outcome.get("path"), audio_path))
            # A skipped isolation gives the film's own sound back. That's never told: a film that waits behind this one would remove it.
            relay.only_file_left(None if outcome.get("path") == audio_path else outcome.get("path"))
            utils.REQUEST_TRACKED_FILES_VAR.reset(token)
            utils.THREAD_CONTEXT.uvr_progress_sink = None
            utils.THREAD_CONTEXT.job_temp_dir = None
            if abort.is_set():  # the request stopped waiting, so its folder may have gone before this thread's last file
                _remove_unclaimed(outcome, audio_path)  # the stream looked for it before it was there
                importlib.import_module("modules.core.job_temp").remove_orphan(job_dir)
            # A separator refers to itself. The card's one, dropped when the job goes to the CPU, leaves it only with a collection.
            gc.collect()
            utils.clear_gpu_cache()

    thread = threading.Thread(target=_run, name="uvr-separate", daemon=True)
    yield from _held_up(_LEFT_BEHIND.get(handle))
    relay.beat()  # the wait for the earlier one isn't this one's
    thread.start()
    try:
        yield from _heartbeats(thread, relay)
        if "error" in outcome:
            raise RuntimeError(outcome["error"])
        outcome["handed_over"] = True  # from here the parent owns the result and removes it
        result = {"event": "result", "path": outcome.get("path", audio_path), "state": _state(handle)}
        if outcome.get("skipped"):
            result["skipped"] = outcome["skipped"]  # why isolation was skipped, for the request's task
        yield result
    finally:
        abort.set()
        thread.join(timeout=_JOIN_SEC)
        if thread.is_alive():
            _LEFT_BEHIND[handle] = (thread, relay)
        _remove_unclaimed(outcome, audio_path)


def _held_up(earlier: Optional[tuple[threading.Thread, ProgressRelay]]) -> Iterator[dict[str, Any]]:
    """Tell how a dropped separation gets on while it still holds the manager, and which files it has: when this process is
    ended for it, nobody else knows of them any more."""
    while earlier and earlier[0].is_alive():
        earlier[0].join(timeout=_HEARTBEAT_SEC)
        yield {**earlier[1].tick(held_up=True), "files": list(earlier[1].files)}


def _heartbeats(thread: threading.Thread, relay: ProgressRelay) -> Iterator[dict[str, Any]]:
    """Yield the newest progress (a ``tick`` when there is none) while the thread runs, then any last update."""
    while thread.is_alive():
        thread.join(timeout=_HEARTBEAT_SEC)
        if thread.is_alive():
            yield relay.take() or relay.tick()
    last = relay.take()
    if last:
        yield last


def _remove_unclaimed(outcome: dict[str, Any], audio_path: str) -> None:
    """Remove a separated stem the parent never received (the stream closed before the result).

    Both sides look, the stream after its wait and the thread at its end, as either can be the last. A result is only handed
    over once the thread has ended, so the thread never takes one from the parent.
    """
    path = outcome.get("path")
    if path and path != audio_path and not outcome.get("handed_over"):
        with contextlib.suppress(OSError):
            os.remove(path)


def worker_main(conn: Connection) -> None:
    """Entry point for the spawned preprocessing worker."""
    worker_runtime.configure_worker_logging("prep-worker")
    worker_runtime.serve(
        conn,
        handlers={"load": _load, "unload": _unload, "offload": _offload, "state": _state},
        stream_handlers={"separate": _separate},
    )
