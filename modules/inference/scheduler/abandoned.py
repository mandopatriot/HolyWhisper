"""Stops a transcription at its next check once its client has gone, so the client's retry doesn't queue behind it."""

import asyncio
import contextlib
import threading

import anyio

from modules.core import utils

ERROR = ("Cancelled: the client disconnected before the job finished", 499)


class JobAbandoned(BaseException):
    """Not an Exception: the pipeline's fallbacks would take it for a failure and try another way."""


def pending() -> bool:
    """Whether this thread's job has lost its client."""
    gone = getattr(utils.THREAD_CONTEXT, "client_gone", None)
    return isinstance(gone, threading.Event) and gone.is_set()


def check() -> None:
    """Stop the job here if its client has gone. Never call it with a worker's stream open."""
    if pending():
        raise JobAbandoned


async def run(request, job, *, limiter=None) -> tuple:
    """``job``'s ``(result, path, error)`` from a worker thread, stopped if the client leaves. The form must have been read."""
    gone = utils.THREAD_CONTEXT.client_gone = threading.Event()

    async def _watch() -> None:
        with contextlib.suppress(RuntimeError, TypeError, AttributeError):  # not known to be gone, so the job runs to its end
            while (await request.receive())["type"] != "http.disconnect":
                pass  # the rest of a body no route reads
            gone.set()

    watcher = asyncio.ensure_future(_watch())
    try:
        return await anyio.to_thread.run_sync(job, limiter=limiter)
    except JobAbandoned:
        return None, None, ERROR
    finally:
        watcher.cancel()
