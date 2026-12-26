"""How good a place in a text is for a line or a cue to end (subtitle_layout)."""

import re

from modules.core import unspaced_text

_SENTENCE_END = (".", "?", "!", "…", '."', '?"', '!"', "。", "？", "！", "。」", "？」", "！」", "。』", "។", "။")
_CLAUSE_END = (",", ";", ":", "—", "–", '",', "、", "，", "；", "：", "၊")
#: Words a new phrase usually starts with; breaking just before one keeps the phrase whole.
_PHRASE_STARTERS = frozenset(
    "and but or nor so because although though while when whenever where if unless until "
    "before after since that which who whom whose what how why to in on at for with from "
    "into onto about than then".split()
)
#: Not a phrase starter: "of" binds to the noun before it ("one of", "a manor of yours").
#: Words a line or cue should not end on: they belong with what follows.
_WEAK_ENDINGS = frozenset(
    "a an the my your his her its our their this these those some any no every each "
    "to of in on at for with from into by as and or but nor if i i'm i'll i've i'd "
    "you're we're they're he's she's it's not very".split()
)
#: A full stop that ends an abbreviation, not a sentence: "U.S.", "Mr.", "Dr.", "etc.".
_ABBREVIATION = re.compile(r"^(?:[A-Za-z]\.){2,}$|^(?:mr|mrs|ms|dr|st|jr|sr|vs|etc|mt|lt|sgt|capt|gen|col)\.$", re.IGNORECASE)
_BREAK_COST = {"sentence": 0.0, "clause": 1.0, "phrase": 2.0, "other": 4.0, "compound": 5.0, "inside": 8.0}
_WEAK_ENDING_COST = 4.0
_STRIP = "\"'.,;:!?…—–()[]"


def cost(tokens: list[str], last: int) -> float:
    """How good a break after token ``last`` is; the end of the segment is a free break."""
    if last >= len(tokens) - 1:
        return 0.0
    word = tokens[last]
    found = kind(word, tokens[last + 1])
    # A sentence end is never a weak ending, even when the word is one ("No.", "Not this.").
    weak = _WEAK_ENDING_COST if found != "sentence" and word.lower().strip(_STRIP) in _WEAK_ENDINGS else 0.0
    return _BREAK_COST[found] + weak


def kind(word: str, following: str) -> str:
    """What a break between the two words is: at a sentence or clause end, before a phrase, or worse."""
    if word.endswith(_SENTENCE_END) and not _ABBREVIATION.match(word):
        return "sentence"
    if word.endswith(_CLAUSE_END):
        return "clause"
    if following.lower().strip(_STRIP) in _PHRASE_STARTERS:
        return "phrase"
    return unspaced_text.break_kind(word, following)
