"""Put a second decode's capitals and punctuation on the words of the first one.

A lowercase stream decoded again comes back with capitals and punctuation, but the second decode can mishear or drop a word that
the first one had right ("pantry" came back as "Henry"). Here every word of the first decode stays, and so does its time. A word
only takes the look it has in the second decode, where both have it in the same order. A word they don't share stays as it was.
Its look includes the apostrophe, so "dont" becomes "don't", and now and then a "were" that was right becomes "we're". A capital
the first decode has stays.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import List, Tuple

#: A word with what stands before it, the marks after it, and the letter or hyphen that follows without a space.
_WORD = re.compile(r"([¿¡]*)([^\W_]+(?:['’][^\W_]+)*)([.,!?;:…]*)(?=(\S?))")
#: One word: what stands before it, the word, and the marks after it.
_Look = Tuple[str, str, str]
#: "I", "I'm", "I'll": its capital says nothing about where a sentence starts.
_I = re.compile("I(['’].*)?")
#: A short form or an initial, whose point ends no sentence where the next word is small. Not "I".
_SHORT = re.compile("[a-hj-z]|mr|mrs|ms|dr|st|jr|sr|prof|vs|etc", re.IGNORECASE)


def _looks(text: str) -> List[_Look]:
    return [match.group(1, 2, 3) for match in _WORD.finditer(text)]


def _keys(looks: List[_Look]) -> List[str]:
    """The words without capitals and apostrophes, to compare them by."""
    return [re.sub("['’]", "", word.lower()) for _, word, _ in looks]


def _pairs(old: List[_Look], new: List[_Look]) -> dict:
    """The place in ``new`` of each word of ``old`` that both have in the same order.

    Compared from the end: when the decoder's words hold a line twice, the last try is the one that stays.
    """
    blocks = SequenceMatcher(None, _keys(old)[::-1], _keys(new)[::-1], autojunk=False).get_matching_blocks()
    return {len(old) - 1 - block.a - step: len(new) - 1 - block.b - step for block in blocks for step in range(block.size)}


def shared(old_text: str, new_text: str) -> float:
    """Which part of the old words the new text has, in the same order."""
    old = _looks(old_text)
    return len(_pairs(old, _looks(new_text))) / len(old) if old else 0.0


def _ends(marks: str) -> bool:
    """Whether a sentence ends with these marks; after "..." it can go on."""
    return marks[-1:] in (".", "!", "?") and not marks.endswith("..")


def _marks_at(looks: List[_Look], place: int) -> str:
    return looks[place][2] if place >= 0 else ""


def _is_initial(looks: List[_Look], place: int) -> bool:
    """Whether a single letter and its point stand there. "3." is a number, and "m..." breaks off."""
    _, word, marks = looks[place]
    return len(word) == 1 and word.isalpha() and marks[:1] == "." and marks[1:2] != "."


def _ends_with_the_time(looks: List[_Look], place: int) -> bool:
    """Whether the sentence ends with the "a.m." or "p.m." there: nothing else follows its point, and then a capital that isn't "I"'s."""
    said, following = f"{looks[place - 1][1]}{looks[place][1]}", looks[place + 1][1]
    return said.lower() in ("am", "pm") and looks[place][2] == "." and following[:1].isupper() and not _I.fullmatch(following)


def _marks_before(looks: List[_Look], place: int) -> str:
    """The marks at the word there, without the last point of "p.m." or "U.S.", which ends no sentence; only a time can end one."""
    if not (place > 0 and _is_initial(looks, place - 1) and _is_initial(looks, place)):
        return _marks_at(looks, place)
    return "." if _ends_with_the_time(looks, place) else looks[place][2][1:]


def _marks_after(index: int, new: List[_Look], pairs: dict) -> str:
    """The marks after an old word: those after its twin, or those before the next word's twin when that says more.

    A comma isn't written twice where the second decode dropped a word; the end of a sentence is, or the next capital has none before it.
    """
    after, place = _marks_at(new, pairs.get(index, -1)), pairs.get(index + 1, 0) - 1
    before = _marks_before(new, place)
    if _ends(before):
        return after if _ends(after) else before
    return after if after or place in pairs.values() else before


def _capital(word: str) -> str:
    return word[:1].upper() + word[1:]


def _look_of(index: int, word: str, new: List[_Look], pairs: dict) -> tuple:
    """What stands before the word, and the word: from ``new`` where that has it too, but a capital it has already stays."""
    if index not in pairs:
        return "", word
    lead, twin, _ = new[pairs[index]]
    return lead, word if twin.islower() and not word.islower() else twin


def _goes_on(index: int, new: List[_Look], pairs: dict) -> bool:
    """Whether ``new`` has the next word right after a short form and its point, in lowercase: "Mr. and" is one sentence.

    After any other word it's two: Whisper often begins a segment small, also after a full stop.
    """
    place = pairs.get(index, len(new))
    if pairs.get(index + 1) != place + 1:
        return False
    _, word, marks = new[place]
    return marks == "." and bool(_SHORT.fullmatch(word)) and new[place + 1][1].islower()


def _sentence_over(index: int, marks: str, new: List[_Look], pairs: dict) -> bool:
    return _ends(marks) and not _goes_on(index, new, pairs)


def _dressed(old: List[_Look], new: List[_Look], capitals: bool) -> List[_Look]:
    """``old`` in the look of ``new``. With ``capitals`` a word after the end of a sentence gets one, also where ``new`` lost that end."""
    pairs, out, starts = _pairs(old, new), [], False
    for index, (_, word, marks) in enumerate(old):
        lead, look = _look_of(index, word, new, pairs)
        marks = marks or _marks_after(index, new, pairs)
        out.append((lead, _capital(look) if starts else look, marks))
        starts = capitals and _sentence_over(index, marks, new, pairs)
    return out


def dress(pieces: List[str], new_text: str) -> List[str]:
    """``pieces`` (the old segments, in order) with the capitals and punctuation of ``new_text``. No word comes or goes."""
    return _written(pieces, new_text, capitals=True)


def copied(words: List[str], text: str) -> List[str]:
    """The ``words`` of one segment written as in its ``text``, which has its look already: "p.m." there ends no sentence."""
    return _written(words, text, capitals=False)


def _written(pieces: List[str], text: str, *, capitals: bool) -> List[str]:
    looks = [_looks(piece) for piece in pieces]
    ready = iter(_dressed([look for piece in looks for look in piece], _looks(text), capitals))
    return [_WORD.sub(lambda match: _fit(match, next(ready)), piece) for piece in pieces]


def _fit(match: re.Match, look: _Look) -> str:
    """The word in its new look; no marks where the old text goes on without a space ("uh-oh")."""
    lead, word, marks = look
    return f"{lead}{word}{match[3] if match[4] else marks}"
