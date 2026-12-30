"""The lines FW_EARLY_STOP_SEARCH added (fw_early_stop) go around the steps behind the decode.

The lowercase repair looks at neighbours: an added line could make or break a run of lowercase lines, and today's lines would
be decoded again, or no longer. So it gets the lines as they are without the added ones, and those come back in their places.
Where today's last line had to end earlier for the first added one, or to take other times, the repair still gets it as it is.

A word that starts a sentence can fall across a place where the VAD took a silence out. The library puts it on the side its middle
is on, and in the film "Bring" can then stand a minute before "the lamp." In an added line it goes right before the word it was
heard with.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Callable, Dict, Generator, Iterable, Iterator, List, NamedTuple

from modules.core import subtitle_breaks

_WORD_CHARS = re.compile(r"[^\w\s]")
#: Words of one line follow each other without a pause in what the decoder hears. In the film they're this far apart only where the VAD cut.
_CUT_SEC = 2.0


class AddedTokens(list):
    """An added line's tokens. The library passes a line's list on as it is, so the line can be told by it."""


class ShownTokens(AddedTokens):
    """The tokens of today's last line as it's shown before an added one. The line as it is without them comes right behind it."""

    def __init__(self, tokens: List[int]) -> None:
        super().__init__(tokens)
        self.today = tokens  # the very list the other one has


def is_added(segment: Any) -> bool:
    """Whether the longer search brought this line."""
    return isinstance(getattr(segment, "tokens", None), AddedTokens)


class _Aside(NamedTuple):
    """What the repair doesn't get: the added lines, and by the tokens of today's lines the ones that show them."""

    added: List[Any]
    shown: Dict[int, Any]


def around(repair: Callable[[tuple], tuple], result: tuple) -> tuple:
    """``repair`` of the engine's ``(segments, info)``, with the added lines put back afterwards."""
    aside = _Aside([], {})
    segments, info = result
    repaired, info = repair((_set_aside(segments, aside), info))
    return _put_back(repaired, aside), info


def _set_aside(segments: Iterable[Any], aside: _Aside) -> Iterator[Any]:
    for segment in segments:
        if not is_added(segment):
            yield segment
        elif isinstance(segment.tokens, ShownTokens):
            aside.shown[id(segment.tokens.today)] = segment
        else:
            aside.added.append(_with_its_words(segment))


def _with_its_words(line: Any) -> Any:
    """The added line, each word that starts a sentence before a cut right before the next word."""
    if not line.words:
        return line
    before = [".", *(word.word for word in line.words)]
    words = [*map(_beside_the_next, before, line.words, line.words[1:]), line.words[-1]]
    start = line.start if words[0] is line.words[0] else words[0].start  # a word can begin before its line, and that line stays
    return dataclasses.replace(line, start=start, words=words)


def _beside_the_next(before: str, word: Any, following: Any) -> Any:
    """The word, moved to the next one when a cut lies between them. It keeps its length."""
    if following.start - word.end <= _CUT_SEC or not _starts_sentence(before, word.word):
        return word
    return dataclasses.replace(word, start=max(word.end, following.start - (word.end - word.start)), end=following.start)


def _starts_sentence(before: str, word: str) -> bool:
    """Whether the word starts a sentence and goes on without a mark. After one the pause can be real: "Marta, ... is that you?".
    The point after "Mr." ends no sentence."""
    said = word.strip()
    return subtitle_breaks.kind(before.strip(), said) == "sentence" and said[:1].isupper() and said[-1:].isalnum()


def _put_back(lines: Iterable[Any], aside: _Aside) -> Iterator[Any]:
    """An added line has been read before the line behind it comes, so nothing arrives too late for its place. So has the
    line that shows one of today's, which comes before it. Lines wait until one begins where no added line lies: only then
    it's known what the repair wrote in the places before it."""
    said, held = "", []
    for line in lines:
        line = _as_shown(line, aside.shown.pop(id(line.tokens), None))
        if not any(added.start < line.start < added.end for added in aside.added):
            said = yield from _merged(held, _due(aside.added, line), said, _said(line))
            held = []
        held.append(line)
        if not aside.added:
            said = yield from _merged(held, [], said, "")
            held = []
    yield from _merged(held, aside.added, said, "")


def _merged(lines: List[Any], waiting: List[Any], said: str, behind: str) -> Generator[Any, None, str]:
    """These lines and the added ones, which are used up. Takes and gives back what the line before says."""
    waiting[:] = [added for added in waiting if not _covered(added, lines)]
    for line in lines:
        yield from _new(_due(waiting, line), said, _said(line))
        yield _ending_before(line, waiting)
        said = _said(line)
    yield from _new(waiting, said, behind)
    return said


def _as_shown(line: Any, shown: Any) -> Any:
    """The line with the times it's shown with, when the repair left it its words. It may have given them another look."""
    if shown is None:
        return line
    words = [dataclasses.replace(word, start=at.start, end=at.end) for word, at in zip(line.words, shown.words)]
    return dataclasses.replace(line, start=shown.start, end=shown.end, words=words)


def _ending_before(line: Any, waiting: List[Any]) -> Any:
    """The line, ending where the next added one begins at the latest. Only one the repair wrote anew can still reach into it."""
    start = min((added.start for added in waiting), default=line.end)
    if not line.start < start < line.end:
        return line
    return dataclasses.replace(line, end=start, words=line.words and [_word_before(word, start) for word in line.words])


def _word_before(word: Any, end: float) -> Any:
    return dataclasses.replace(word, start=min(word.start, end), end=min(word.end, end))


def _due(waiting: List[Any], line: Any) -> List[Any]:
    """Takes the added lines that begin before this one out of ``waiting``."""
    due = [added for added in waiting if added.start < line.start]
    waiting[:] = [added for added in waiting if added.start >= line.start]
    return due


def _covered(added: Any, lines: List[Any]) -> bool:
    """The repair decoded this place again and wrote there itself: its lines lie over half of it or more."""
    shared = sum(max(0.0, min(line.end, added.end) - max(line.start, added.start)) for line in lines)
    return shared >= (added.end - added.start) / 2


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
