"""The server's stop, for the code that has to give up on it. Imports nothing, so the worker channel can use it."""

import threading

#: Set once, when the server is told to stop. Never cleared: the process ends.
REQUESTED = threading.Event()


class JobAbandoned(BaseException):
    """Not an Exception: the pipeline's fallbacks would take it for a failure and try another way."""


def check() -> None:
    """End this job here if the server is stopping."""
    if REQUESTED.is_set():
        raise JobAbandoned
