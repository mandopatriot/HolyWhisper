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
    return len(looks[place][1]) == 1 and looks[place][2] == "."


def _marks_before(looks: List[_Look], place: int) -> str:
    """The marks at the word there, none at the last letter of "p.m." or "U.S.": its point ends no sentence."""
    if place > 0 and _is_initial(looks, place - 1) and _is_initial(looks, place):
        return ""
    return _marks_at(looks, place)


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


def _dressed(old: List[_Look], new: List[_Look], capitals: bool) -> List[_Look]:
    """``old`` in the look of ``new``. With ``capitals`` a word after the end of a sentence gets one, also where ``new`` has none."""
    pairs, out, starts = _pairs(old, new), [], False
    for index, (_, word, marks) in enumerate(old):
        lead, look = _look_of(index, word, new, pairs)
        marks = marks or _marks_after(index, new, pairs)
        out.append((lead, _capital(look) if starts else look, marks))
        starts = capitals and _ends(marks)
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
