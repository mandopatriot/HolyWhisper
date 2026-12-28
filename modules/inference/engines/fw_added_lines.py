"""The lines FW_EARLY_STOP_SEARCH added (fw_early_stop) go around the steps behind the decode.

The lowercase repair looks at neighbours: an added line could make or break a run of lowercase lines, and today's lines would
be decoded again, or no longer. So it gets the lines as they are without the added ones, and those come back in their places.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Iterator, List

from modules.core import config_intel

_WORD_CHARS = re.compile(r"[^\w\s]")


class AddedTokens(list):
    """An added line's tokens. The library passes a line's list on as it is, so the line can be told by it."""


def is_added(segment: Any) -> bool:
    """Whether the longer search brought this line."""
    return isinstance(getattr(segment, "tokens", None), AddedTokens)


def without(segments: Iterable[Any]) -> Iterator[Any]:
    """The lines there are without the longer search."""
    return (segment for segment in segments if not is_added(segment))


def around(repair: Callable[[tuple], tuple], result: tuple) -> tuple:
    """``repair`` of the engine's ``(segments, info)``, with the added lines put back afterwards."""
    if not config_intel.FW_EARLY_STOP_SEARCH:
        return repair(result)
    waiting: List[Any] = []
    segments, info = result
    repaired, info = repair((_set_aside(segments, waiting), info))
    return _put_back(repaired, waiting), info


def _set_aside(segments: Iterable[Any], waiting: List[Any]) -> Iterator[Any]:
    for segment in segments:
        if is_added(segment):
            waiting.append(segment)
        else:
            yield segment


def _put_back(lines: Iterable[Any], waiting: List[Any]) -> Iterator[Any]:
    """An added line has been read before the line behind it comes, so nothing arrives too late for its place."""
    said = ""
    for line in lines:
        waiting[:] = [added for added in waiting if not _covers(line, added)]
        yield from _new(_due(waiting, line), said, _said(line))
        yield line
        said = _said(line)
    yield from _new(waiting, said, "")


def _due(waiting: List[Any], line: Any) -> List[Any]:
    """Takes the added lines that begin before this one out of ``waiting``."""
    due = [added for added in waiting if added.start < line.start]
    waiting[:] = [added for added in waiting if added.start >= line.start]
    return due


def _covers(line: Any, added: Any) -> bool:
    """The repair decoded this place again and wrote a line there itself."""
    return line.start <= (added.start + added.end) / 2 <= line.end


def _new(added: List[Any], before: str, behind: str) -> List[Any]:
    """Without the ones that only say what the line before or behind says: of three such lines in a row one is kept, and
    that could cost one of today's."""
    first, last = 0, len(added)
    while first < last and _said(added[first]) == before:
        first += 1
    while last > first and _said(added[last - 1]) == behind:
        last -= 1
    return added[first:last]


def _said(line: Any) -> str:
    text = line.text.strip()
    return " ".join(_WORD_CHARS.sub("", text.lower()).split()) or text
