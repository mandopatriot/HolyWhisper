"""Stops a job at its next check once its client has gone, so the client's retry doesn't queue behind it.

Language detections that share one answer (detect_coalescing) run to their end, as somebody else may still wait for it. A stopping
server stops every job.
"""

import asyncio
import contextlib
import threading

import anyio

from modules.core import utils
from modules.inference import stopping
from modules.inference.stopping import JobAbandoned


def error() -> tuple[str, int]:
    """Why the job ended, and its HTTP status."""
    if stopping.REQUESTED.is_set():
        return "Cancelled: the server stopped before the job finished", 503
    return "Cancelled: the client disconnected before the job finished", 499


def outcome() -> dict:
    """The same as a job's fields in the task list and the history."""
    message, code = error()
    return {"status": "cancelled", "stage": "Cancelled", "result": {"error": message, "status_code": code}}


def pending() -> bool:
    """Whether this thread's job has lost its client, or the server is stopping."""
    if stopping.REQUESTED.is_set():
        return True
    gone = getattr(utils.THREAD_CONTEXT, "client_gone", None)
    return isinstance(gone, threading.Event) and gone.is_set()


def check() -> None:
    """Stop the job here if nobody waits for it any more. Never call it with a worker's stream open."""
    if pending():
        raise JobAbandoned


@contextlib.asynccontextmanager
async def watching(request):
    """An event that is set once the client leaves. The form must have been read."""
    gone = threading.Event()

    async def _watch() -> None:
        with contextlib.suppress(RuntimeError, TypeError, AttributeError):  # not known to be gone, so the job runs to its end
            while (await request.receive())["type"] != "http.disconnect":
                pass  # the rest of a body no route reads
            gone.set()

    watcher = asyncio.ensure_future(_watch())
    try:
        yield gone
    finally:
        watcher.cancel()


async def run(request, job, *, limiter=None) -> tuple:
    """``job``'s ``(result, path, error)`` from a worker thread, stopped if the client leaves."""
    async with watching(request) as utils.THREAD_CONTEXT.client_gone:
        try:
            return await anyio.to_thread.run_sync(job, limiter=limiter)
        except JobAbandoned:
            return None, None, error()
