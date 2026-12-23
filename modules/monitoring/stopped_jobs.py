"""The jobs a stop cut off, one per line in a small file beside the history until the next save takes them over.

A save reads and rewrites the whole history. With 1000 films in it that takes seconds, for each job, and a stop doesn't have them.
"""

import contextlib
import json
import os
from typing import Any


def _file(history_file: str) -> str:
    return f"{history_file}.stopped"


def add(history_file: str, job: dict[str, Any]) -> None:
    """Write ``job`` to the end of the file in one piece, so that jobs ending at the same moment don't mix."""
    with open(_file(history_file), "ab", buffering=0) as file:
        file.write(json.dumps(job).encode() + b"\n")


def read(history_file: str) -> list[dict[str, Any]]:
    """The jobs, newest first. A line that broke off is left out."""
    jobs: list[dict[str, Any]] = []
    with contextlib.suppress(OSError), open(_file(history_file), encoding="utf-8") as file:
        for line in file:
            with contextlib.suppress(json.JSONDecodeError):
                jobs.insert(0, json.loads(line))
    return jobs


def remove(history_file: str) -> None:
    """Delete the file, once the history has its jobs. If it stays, they are told apart by their ids."""
    with contextlib.suppress(OSError):
        os.remove(_file(history_file))
