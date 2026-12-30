"""Japanese segments with a long pause in them: the words on either side stay together, broken between phrases."""

import copy
from unittest import mock

import pytest

from modules.core import subtitle_layout


@pytest.fixture(autouse=True)
def _defaults():
    with mock.patch.multiple(
        "modules.core.config_subtitles",
        SUBTITLE_MIN_DURATION=1.0,
        SUBTITLE_MAX_CPS=20.0,
        SUBTITLE_MAX_DURATION=5.0,
        SUBTITLE_MIN_GAP=0.084,
        SUBTITLE_READABILITY=frozenset(),
    ):
        yield


def _segment(pieces, each=0.2):
    """``pieces`` as words of 0.2 s, one right after the other. A number is a pause."""
    words, now = [], 10.0
    for piece in pieces:
        if isinstance(piece, float):
            now += piece
            continue
        words.append({"word": piece, "start": round(now, 3), "end": round(now + each, 3)})
        now += each
    return {"start": 10.0, "end": words[-1]["end"], "text": "".join(word["word"] for word in words), "words": words}


def _texts(segment):
    return [cue["text"] for cue in subtitle_layout.lay_out([copy.deepcopy(segment)], max_line_width=42, max_lines=2)]


def test_the_words_after_a_long_pause_stay_together():
    """No space gets in between them."""
    pieces = ["ねえ", "、", 24.0, "今日", "は", "早く", "家", "に", "帰って", "、", "みんな", "で", "晩", "ご飯", "を", "食べ", "ましょう"]
    assert _texts(_segment(pieces)) == ["ねえ、", "今日は早く家に帰って、\nみんなで晩ご飯を食べましょう"]


def test_a_joined_cue_is_broken_between_its_phrases():
    """At the comma, not where the last piece was put on. The space the text has there stays."""
    pieces = ["ねえ", "、", 14.0, "みんな", "で", "早く", "帰って", "、", "晩", "ご飯", "を", " 食べ", "ましょう", "ね"]
    assert _texts(_segment(pieces)) == ["ねえ、", "みんなで早く帰って、\n晩ご飯を 食べましょうね"]


def test_a_text_cut_into_single_characters_is_whole_again():
    """A pause inside the first word's time had every character stand alone."""
    pieces = ["お腹", 70.0, "で", "何", "か", "が", "命", "を", "食い", "荒らし", "とる"]
    assert _texts(_segment(pieces, each=0.15)) == ["お腹", "で何かが命を食い荒らしとる"]
