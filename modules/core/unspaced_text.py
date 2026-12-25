"""Line breaking and line width for scripts written without spaces (Japanese, Chinese, Thai, Lao, Khmer, Burmese).

The layout works on a list of tokens it may break between. For these scripts a token is an
engine word where the word times spell the text, else a character with whatever may not be
parted from it. A token that follows the one before it without a space is a :class:`Glued`.
"""

import functools
import re
import unicodedata
from collections.abc import Callable
from itertools import accumulate, pairwise

_HIRAGANA = "\u3041-\u309f"
_KATAKANA = "\u30a1-\u30fa\u30fc-\u30ff\u31f0-\u31ff\uff66-\uff9f"
_HAN = "\u3005-\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
_FULL_PUNCTUATION = "\u3001-\u3004\u3008-\u303f\u30fb\uff01-\uff65"
_CJK = _HIRAGANA + _KATAKANA + _HAN + _FULL_PUNCTUATION
_THAI_LAO_BURMESE_KHMER = "\u0e01-\u0eff\u1000-\u109f\u1780-\u17ff"
_MARKS = "".join(
    chr(c) for c in (*range(0xE01, 0xF00), *range(0x1000, 0x10A0), *range(0x1780, 0x1800)) if unicodedata.category(chr(c))[0] == "M"
)

#: A music note stays with the text before it, and one that opens the text with what follows.
_NOTES = "♪♫♬"
#: Never first on a line: closing punctuation, small kana and "ん", vowel signs and tone marks, Japanese voice marks written
#: apart from their kana, and the selectors that pick a character's form.
_NOT_FIRST = (
    "、。，．・：；？！゛゜ヽヾゝゞ々ー〜～」』】〕〉》〗〙）］｝｡､･｣ﾞﾟｰ％℃…‥—–·”’"
    "ぁぃぅぇぉっゃゅょゎゕゖんァィゥェォッャュョヮヵヶㇰ-ㇿｧ-ｯ"
    + r"""!%),.:;?\]}"'"""
    + "ะาำๅๆฯະາຳຽໆ។-ៗ၊။"
    + _MARKS
    + _NOTES
    + "\u3099\u309a\ufe00-\ufe0f\U000e0100-\U000e01ef"
)
#: Never last on a line: opening punctuation, a number before its counter, vowels written before
#: their consonant, and the signs that need the next consonant.
_NOT_LAST = "「『【〔〈《〖〘（［｛｢“‘￥＄" + r"""(\[{$¥#"'""" + "0-9０-９" + "เ-ไເ-ໄ\u0e31\u0e47\u0eb1\u0ebb\u17d2\u1039"
_BREAK = re.compile(
    rf"(?<=.)(?=.)(?<!^[{_NOTES}])"
    rf"(?<![{_NOT_LAST}])(?![{_NOT_FIRST}])(?!(?<=[{_KATAKANA}])[{_KATAKANA}])"
    rf"(?!(?<=つ)目|(?<=[おご])[^{_HIRAGANA}])"  # "6つ目", and the prefixes of "お金" and "ご無礼"
    r"(?![\u1000-\u1021]\u1037?[\u1039\u103a]|[\u1780-\u17a2]\u17cb)"  # a Burmese or Khmer consonant that closes its syllable
    rf"(?:(?<=[{_CJK}{_THAI_LAO_BURMESE_KHMER}])|(?=[{_CJK}{_THAI_LAO_BURMESE_KHMER}]))"
)
#: Katakana is a name as a rule, but a scream or a laugh ("ギャーーー") can be longer than a line. Where such a run may break:
#: not before a small kana or a long mark, unless that is what is drawn out.
_KATAKANA_RUN = re.compile(f"[{_KATAKANA}]+")
_INSIDE_KATAKANA = re.compile(rf"(?<=([{_KATAKANA}]))(?:(?=\1)|(?=[{_KATAKANA}])(?![{_NOT_FIRST}]))")
_UNSPACED = re.compile(f"[{_CJK}{_THAI_LAO_BURMESE_KHMER}]")
_UNSPACED_PAIR = re.compile(f"[{_CJK}{_THAI_LAO_BURMESE_KHMER}]{{2}}")
_CJK_CHARACTER = re.compile(f"[{_CJK}]")
_HANGUL = re.compile("[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_SOUTHEAST_ASIAN = re.compile(f"[{_THAI_LAO_BURMESE_KHMER}]")
_FULL_WIDTH = re.compile("[\u3001-\u30ff\u31f0-\u31ff\uff01-\uff60\uffe0-\uffe6" + _HAN + "]")
#: Japanese phrases mostly end in hiragana, so the next kanji, katakana or Latin letter starts one. A verb's stem often
#: goes on with a kanji, as in "引き入れる" and "買い物", and "を" always ends a phrase.
_JAPANESE_PHRASE = re.compile(rf"を|(?![いきしちひみりぎじびえけせめげべっ][{_HAN}])[{_HIRAGANA}][おご]?[^{_HIRAGANA}]")
#: Hiragana goes on from what is before it (an ending or a particle), and the others show no word ends.
_MID_PHRASE = re.compile(f".[{_HIRAGANA}{_THAI_LAO_BURMESE_KHMER}]")
_SEAMS = ((_JAPANESE_PHRASE, "phrase"), (_MID_PHRASE, "inside"), (re.compile(f"[{_HAN}]{{2}}"), "compound"))

#: What a character counts against the 42 of a Latin line, from Netflix's limits: 16 full-width
#: characters a line (Chinese; Japanese for the hard of hearing), 35 Thai ones without the marks.
_FULL_WIDTH_COUNTS = 42 / 16
_SOUTHEAST_ASIAN_COUNTS = 19 / 16


class Glued(str):
    """A token written straight after the one before it, with no space."""


def applies(text: str) -> bool:
    """Whether ``text`` may be broken elsewhere than at its spaces. Korean uses spaces."""
    return bool(_UNSPACED.search(text)) and not _HANGUL.search(text)


def gap(token: str) -> int:
    """Characters between a token and the one before it."""
    return 0 if isinstance(token, Glued) else 1


def chain(tokens: list[str], following: list[str]) -> list[str]:
    """The tokens of two texts as one. No space where one Japanese or Chinese text meets another, as inside them."""
    if tokens and following and _CJK_CHARACTER.search(tokens[-1]) and _CJK_CHARACTER.match(following[0]):
        following = [Glued(following[0]), *following[1:]]
    return tokens + following


def join(tokens: list[str]) -> str:
    """The tokens as text, with a space only where there was one."""
    return "".join(token if isinstance(token, Glued) else f" {token}" for token in tokens).removeprefix(" ")


@functools.lru_cache(maxsize=4096)
def width(text: str) -> float:
    """Length of ``text`` in Latin characters."""
    if text.isascii():
        return len(text)
    marks = [unicodedata.category(char) == "Mn" for char in _SOUTHEAST_ASIAN.findall(text)]
    wide = len(_FULL_WIDTH.findall(text)) * (_FULL_WIDTH_COUNTS - 1)
    return len(text) + wide + marks.count(False) * (_SOUTHEAST_ASIAN_COUNTS - 1) - marks.count(True)


def break_kind(word: str, following: str) -> str:
    """How good a break between two tokens is where no punctuation or Latin word decides it."""
    seam = word[-1:] + following
    if gap(following):  # a space these scripts didn't need marks a phrase or a sentence
        return "clause" if _UNSPACED_PAIR.match(seam) else "other"
    return next((kind for pattern, kind in _SEAMS if pattern.match(seam)), "other")


def split(text: str, max_line_width: int, measure=width, words=()) -> tuple[list[str], list[tuple[float, float]] | None]:
    """The tokens of ``text``, and their times where ``words`` spell it."""
    times, starts = _char_times(text, _timed(words))
    tokens: list[str] = []
    offset = 0
    for run in text.split():
        tokens += _pieces(run, offset, starts, lambda part: measure(part) <= max_line_width)
        offset += len(run)
    ends = accumulate(map(len, tokens))
    return tokens, [(times[end - len(token)][0], times[end - 1][1]) for token, end in zip(tokens, ends)] if times else None


def _pieces(run: str, offset: int, starts: set[int], fits: Callable[[str], bool]) -> list[str]:
    """``run`` broken where engine words start inside it, else at every character that allows it."""
    parts = _parted(run, _at_words(run, _breaks(run, fits), {start - offset for start in starts}, fits))
    pieces = [piece for part in parts for piece in _without_long_katakana(part, fits)]
    return [pieces[0], *map(Glued, pieces[1:])]


def _parted(text: str, breaks: list[int]) -> list[str]:
    return [text[first:last] for first, last in pairwise([0, *breaks, len(text)])]


def _at_words(run: str, breaks: list[int], starts: set[int], fits: Callable[[str], bool]) -> list[int]:
    """The breaks where a word starts, and all of them inside a word, or several, too wide for a line."""
    edges = sorted({0, len(run), *starts.intersection(breaks)})
    if len(edges) == 2:
        return breaks
    wide = (range(first, last) for first, last in pairwise(edges) if not fits(run[first:last]))
    return sorted(set(edges).union(*wide).intersection(breaks))


def _breaks(run: str, fits: Callable[[str], bool]) -> list[int]:
    """Where ``run`` may break.

    Thai, Lao, Khmer and Burmese text that fits a line stays whole: a break inside a word
    reads badly there, and nothing in the text shows where its words end.
    """
    if _SOUTHEAST_ASIAN.search(run) and fits(run):
        return []
    return [match.start() for match in _BREAK.finditer(run)]


def _without_long_katakana(piece: str, fits: Callable[[str], bool]) -> list[str]:
    """``piece``, broken inside its katakana as well where that alone is wider than a line."""
    long = [run.span() for run in _KATAKANA_RUN.finditer(piece) if not fits(run[0])]
    return _parted(piece, [match.start() for span in long for match in _INSIDE_KATAKANA.finditer(piece, *span)])


def _timed(words) -> list[tuple[str, float, float]]:
    """Text, start and end of each word; none if one has no times."""
    try:
        return [("".join(str(word["word"]).split()), float(word["start"]), float(word["end"])) for word in words]
    except (KeyError, TypeError, ValueError):
        return []


def _char_times(text: str, words: list[tuple[str, float, float]]) -> tuple[list[tuple[float, float]], set[int]]:
    """Each character's times, spaces aside, and which ones start a word; empty if the words don't spell the text."""
    spelled = [word for word, _, _ in words]
    if "".join(spelled) != "".join(text.split()):
        return [], set()
    times = []
    for word, start, end in words:
        step = (end - start) / max(len(word), 1)
        times += [(start + step * index, start + step * (index + 1)) for index in range(len(word))]
    return times, {0, *accumulate(map(len, spelled))}
