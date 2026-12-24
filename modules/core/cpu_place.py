"""The places for vocal isolation on the processor, so that several don't fight over the same cores. A paused job lends its place."""

import contextlib
import threading

from modules.core import config

_CPU_LOCK = threading.Semaphore(config.CPU_PARALLEL_LIMIT)
_PLACE = threading.local()  # "held": the lock in which this thread has a place, "lent": the one in which it has lent its place


@contextlib.contextmanager
def cpu_lock_ctx():
    """Hold a place for the length of the block."""
    with _CPU_LOCK:
        _PLACE.held = _CPU_LOCK
        try:
            with back_after_pause():
                yield
        finally:
            _PLACE.held = None


def lend() -> None:
    """Give this thread's place back for a pause: the job that this one waits for may need it. Without a place nothing happens."""
    lock = getattr(_PLACE, "held", None)
    if lock:
        _PLACE.held, _PLACE.lent = None, lock
        lock.release()


@contextlib.contextmanager
def back_after_pause():
    """Take a place again at the end if the block has lent it, also after a cancel or an error: cpu_lock_ctx gives it back."""
    try:
        yield
    finally:
        lock = getattr(_PLACE, "lent", None)
        if lock:
            lock.acquire()
            _PLACE.held, _PLACE.lent = lock, None
