"""The jobs a stop cut off, one per line in a small file beside the history until the next save takes them over.

A save reads and rewrites the whole history. With 1000 films in it that takes seconds, for each job, and a stop doesn't have them.
"""

import contextlib
import json
import os
import threading
from typing import Any

from modules.inference import stopping

#: A job is only added once a stop was requested, and the file is only deleted before that. The lock keeps the two apart.
_LOCK = threading.Lock()


def _file(history_file: str) -> str:
    return f"{history_file}.stopped"


def add(history_file: str, job: dict[str, Any]) -> None:
    """Write ``job`` to the end of the file in one piece, so that jobs ending at the same moment don't mix.

    On a line of its own, also after one that a full disk cut off.
    """
    with _LOCK, open(_file(history_file), "ab", buffering=0) as file:
        file.write(b"\n" + json.dumps(job).encode() + b"\n")


def read(history_file: str) -> list[dict[str, Any]]:
    """The jobs, newest first. A line that broke off or holds no job is left out, a broken byte costs only its character."""
    jobs: list[dict[str, Any]] = []
    with contextlib.suppress(OSError), open(_file(history_file), encoding="utf-8", errors="replace") as file:
        for line in file:
            with contextlib.suppress(json.JSONDecodeError):
                job = json.loads(line, strict=False)
                if isinstance(job, dict):
                    jobs.insert(0, job)
    return jobs


def remove(history_file: str) -> None:
    """Delete the file, once the history has its jobs. If it stays, they are told apart by their ids.

    It stays during a stop: a job added since the history was read isn't in there yet.
    """
    with _LOCK, contextlib.suppress(OSError):
        if not stopping.REQUESTED.is_set():
            os.remove(_file(history_file))
