"""How a dead worker process is described, also when the process has no exit status to give."""

import pytest

from modules.inference.engines import worker_deaths


class _Process:
    """Ended with ``exitcode``. ``refusal`` is what asking it to wait raises."""

    def __init__(self, exitcode, refusal=None):
        self.exitcode, self._refusal = exitcode, refusal

    def join(self, timeout=None):
        """Wait for the end, as a process does."""
        assert timeout
        if self._refusal:
            raise self._refusal


@pytest.mark.parametrize(
    ("process", "said"),
    [
        (_Process(-9), "killed by signal 9 (SIGKILL -- most likely the system, out of memory)"),
        (_Process(-11), "killed by signal 11 (SIGSEGV -- native crash in the vendor runtime)"),
        (_Process(-6), "killed by signal 6"),
        (_Process(3), "exit code 3"),
        (_Process(None), "no exit status"),
        (_Process(1, ValueError("process object is closed")), "exit code 1"),
        (_Process(None, AssertionError("can only join a started process")), "no exit status"),
        (None, "no exit status"),
    ],
)
def test_how_it_died(process, said):
    """A process that can't be waited for, or still runs, gives no second error on top of the first."""
    assert worker_deaths.detail(process) == said
