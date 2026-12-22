"""The sound tagger alongside vocal isolation, on a thread of its own.

The tagger reads the request's audio, not the vocal stem, and runs on the CPU, so it doesn't have
to wait for a GPU to finish isolating. ``sung_lines.tag_early`` starts it, ``sung_lines.prepare``
takes the result before the decode, and :func:`scope` stops it when the request ends early.

The thread runs in a copy of the request's context, so its log lines carry the request's file and
task. It never enters the preemption flow, which belongs to the job's thread: it only stands still
while a pause is pending, and the job's thread keeps checking for one while it waits here.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)
_POLL_SEC = 0.1


class _Stopped(Exception):
    """Raised in the tagger's thread at its next pause check once nobody wants the tags."""


class Job:
    """One request's tagging. ``tag`` is called with the pause check to pass to the tagger."""

    def __init__(self, mix_path: str, tag: Callable[[Callable[[], None]], Any], pause_pending: Callable[[], bool]) -> None:
        self.mix_path = mix_path
        self._pause_pending = pause_pending
        self._stop, self._done = threading.Event(), threading.Event()
        self._steps: Any = None
        self._error: Optional[Exception] = None
        run = contextvars.copy_context().run
        threading.Thread(target=run, args=(self._run, tag), name="sound-tagger", daemon=True).start()

    def _run(self, tag: Callable) -> None:
        started = time.monotonic()
        try:
            self._steps = tag(self._yield)
            if self._steps is not None:
                logger.info("[Sung] Sound tagger done alongside vocal isolation (%.1f s)", time.monotonic() - started)
        except _Stopped:
            logger.debug("[Sung] Sound tagger stopped: the tags are no longer needed")
        except _ANY_EXCEPTION as exc:
            self._error = exc
        finally:
            self._done.set()

    def _yield(self) -> None:
        while self._pause_pending() and not self._stop.wait(_POLL_SEC):
            pass
        if self._stop.is_set():
            raise _Stopped

    def stop(self) -> None:
        """Have the thread end at its next pause check. Doesn't wait for it."""
        self._stop.set()

    def result(self, pause: Optional[Callable[[], Any]]) -> Any:
        """What ``tag`` returned, or its exception raised here; ``pause`` is called while waiting."""
        try:
            while not self._done.wait(_POLL_SEC):
                if pause is not None:
                    pause()
        finally:
            self.stop()
        if self._error is not None:
            raise self._error
        return self._steps


_JOB: contextvars.ContextVar[Optional[Job]] = contextvars.ContextVar("early_tagging_job", default=None)


def start(mix_path: str, tag: Callable[[Callable[[], None]], Any], pause_pending: Callable[[], bool]) -> None:
    """Begin this request's tagging, in place of any it had."""
    stop()
    _JOB.set(Job(mix_path, tag, pause_pending))


def take(mix_path: str) -> Optional[Job]:
    """This request's job when it tags ``mix_path``, once; a later call tags again."""
    job = _JOB.get()
    if job is None or job.mix_path != mix_path:
        return None
    _JOB.set(None)
    return job


def stop() -> None:
    """Drop this request's job, if it still has one."""
    job = _JOB.get()
    if job is not None:
        job.stop()
        _JOB.set(None)


@contextlib.contextmanager
def scope() -> Iterator[None]:
    """However the request ends, no tagger is left running for it."""
    try:
        yield
    finally:
        stop()
