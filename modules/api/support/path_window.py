"""The window of a library file a request can ask for: ``start_ms``, ``end_ms`` and ``audio_stream``.

Times are whole milliseconds counted from zero on the film's own clock, so a track that starts
late keeps its lateness. This module only checks the numbers. It opens no file.
"""

import re
from dataclasses import dataclass, replace
from typing import Mapping, Optional

from modules.api.support.client_errors import ClientError

#: The longest window one request may ask for.
MAX_WINDOW_MS = 15 * 60 * 1000

#: Whole and not negative. Twelve digits are over 30 years, and int() never sees an endless one.
_WHOLE_NUMBER = re.compile(r"[0-9]{1,12}")


@dataclass(frozen=True)
class PathWindow:
    """One window: its times in milliseconds, and the audio track counted among audio tracks only."""

    start_ms: int
    end_ms: int
    audio_stream: int = 0

    def cut_to(self, film_end_ms: int) -> "PathWindow":
        """This window with its end no later than the film's. One that starts at the end or later is refused."""
        if self.start_ms >= film_end_ms:
            raise ClientError("start_ms is past the end of the film.")
        return replace(self, end_ms=min(self.end_ms, film_end_ms))


def from_query(query: Mapping[str, str]) -> Optional[PathWindow]:
    """The window the query parameters ask for, or None when they have neither ``start_ms`` nor ``end_ms``.

    ``audio_stream`` alone asks for no window, so such a request is answered as it always was.
    """
    if "start_ms" not in query and "end_ms" not in query:
        return None
    if not query.get("local_path", "").strip():
        raise ClientError("A window needs local_path in the query.")
    window = PathWindow(_whole(query, "start_ms"), _whole(query, "end_ms"), _whole(query, "audio_stream", "0"))
    _check_length(window)
    return window


def _whole(query: Mapping[str, str], name: str, default: str = "") -> int:
    value = query.get(name, default)
    if not _WHOLE_NUMBER.fullmatch(value):
        raise ClientError(f"{name} must be a whole number, 0 or more.")
    return int(value)


def _check_length(window: PathWindow) -> None:
    if window.start_ms >= window.end_ms:
        raise ClientError("start_ms must be before end_ms.")
    if window.end_ms - window.start_ms > MAX_WINDOW_MS:
        raise ClientError("A window can be at most 15 minutes long.")
