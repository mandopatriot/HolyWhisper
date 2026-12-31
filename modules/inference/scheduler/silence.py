"""When a job last reported something, by a clock no change of the computer's time moves."""

import time
from typing import Any

#: A job's key for when it last reported something (``time.monotonic()``). It is in no answer and not in the history.
HEARD_AT = "heard_at"


def note_heard(entry: dict[str, Any]) -> None:
    """Note in a job's entry that it reported something now, also by the computer's clock for a client."""
    entry["last_progress_at"] = time.time()
    entry[HEARD_AT] = time.monotonic()
