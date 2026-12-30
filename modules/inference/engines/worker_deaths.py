"""How a worker process died, for an error or a line in the log."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

_SIGKILL = 9  # by its number: Python has no name for it on Windows

#: What a signal that ended the worker mostly means.
_SIGNAL_NOTES = {
    _SIGKILL: " (SIGKILL -- most likely the system, out of memory)",
    11: " (SIGSEGV -- native crash in the vendor runtime)",
}


def detail(process: Any) -> str:
    """Describe how the worker died, for an error a reader can act on.

    A native crash closes the pipe and surfaces as a bare EOFError, so without the
    exit status the message is just "worker died" with an empty reason. A negative
    code is the fatal signal -- -11 (SIGSEGV) points at the vendor runtime rather
    than at anything in Python.
    """
    # A child that has just died is not reaped until it is waited on, and until then
    # exitcode is None -- which would report "no exit status" for every crash.
    try:
        process.join(timeout=2)
    except (AttributeError, AssertionError, ValueError):
        pass
    try:
        code = int(getattr(process, "exitcode", None))
    except (TypeError, ValueError):
        # Still running, already reaped, or not a real process (tests).
        return "no exit status"
    if code < 0:
        return f"killed by signal {-code}{_SIGNAL_NOTES.get(-code, '')}"
    return f"exit code {code}"


def warn_if_killed(log_tag: str, process: Any, other_way: str) -> None:
    """One warning for a worker that something outside ended. A job that waited for it has its error, an idle one ended unseen.

    ``other_way`` is what helps beside more memory, for a worker that can be switched off.
    """
    if getattr(process, "exitcode", None) == -_SIGKILL:
        logger.warning(
            "[%s] The worker process was killed from outside. The likely cause is that the memory ran out: "
            "give the container more memory%s.",
            log_tag,
            other_way,
        )
