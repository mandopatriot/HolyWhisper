"""SUBTITLE_REPAIR_SHORT_FORMS: bent short forms and a small "i" in English lines (modules/core/short_forms.py)."""

import pytest

from modules.api.support import layout_words
from modules.core import config_subtitles, short_forms


def _line(*words, **more):
    """A line whose words are said one after the other, half a second each."""
    said = [{"word": word, "start": at / 2, "end": at / 2 + 0.5} for at, word in enumerate(words)]
    return {"start": 0.0, "end": len(words) / 2, "text": "".join(words).strip(), "words": said, **more}


def _mended(line, language="en"):
    return short_forms.mended({"segments": [line], "language": language})["segments"][0]


@pytest.mark.parametrize(
    ("written", "right"),
    [
        ("I don' t know", "I don't know"),
        ("Don t go", "Don't go"),
        ("We can' t, we won' t", "We can't, we won't"),
        ("It isn'nt so, he didnn't", "It isn't so, he didn't"),
        ("You don´t say, it´´s late", "You don't say, it's late"),
        ("Don''t. She''ll come", "Don't. She'll come"),
        ("so i said i'm here, i´ll go", "so I said I'm here, I'll go"),
    ],
)
def test_a_bent_form_gets_its_right_one(written, right):
    """In the text and in the words."""
    line = _mended(_line(*(f" {word}" for word in written.split())))
    assert line["text"] == right
    assert "".join(word["word"] for word in line["words"]).strip() == right


@pytest.mark.parametrize(
    "text",
    [
        "Don T. Smith can t it",  # a name, and a word of its own
        "won t",
        "goin' to the rock 'n' roll",
        "i.e. the wi-fi, part i-b",
        "He said 'to go'",
        "I don't know",
        "",
    ],
)
def test_nothing_else_is_touched(text):
    """The line is the very same."""
    line = {"start": 0.0, "end": 1.0, "text": text}
    result = {"segments": [line], "language": "en"}
    assert short_forms.mended(result) is result


def test_the_words_keep_their_times():
    """The one that got the rest of the form lasts to its end, the others stay the same objects."""
    line = _line(" I", " don'", " t", " know")
    said = _mended(line)["words"]
    assert [(word["word"], word["start"], word["end"]) for word in said] == [(" I", 0.0, 0.5), (" don't", 0.5, 1.5), (" know", 1.5, 2.0)]
    assert said[0] is line["words"][0] and len(line["words"]) == 4


def test_two_in_one_line():
    """The first one doesn't move the second."""
    assert _mended(_line(" i", " don'", " t,", " i", " can'", " t"))["text"] == "I don't, I can't"


def test_a_line_without_words():
    """Only the text is there to mend."""
    assert _mended({"text": "i know", "words": None}) == {"text": "I know", "words": None}


@pytest.mark.parametrize(
    ("line", "answer", "mends"),
    [("en", "it", True), ("it", "en", False), (None, "en", True), (None, "English", True), (None, "it", False), (None, None, False)],
)
def test_only_english_lines(line, answer, mends):
    """ "i" is a word in Italian. The line's own language counts first."""
    said = {"text": "i know", "language": line} if line else {"text": "i know"}
    assert (_mended(said, answer)["text"] == "I know") is mends


@pytest.mark.parametrize(
    ("on", "params", "text"),
    [
        (True, {}, "I know"),
        (False, {}, "i know"),
        (True, {"max_line_width": 40}, "i know"),
        (True, {"subtitle_highlight_words": True}, "i know"),
    ],
)
def test_only_what_the_server_lays_out(monkeypatch, on, params, text):
    """A client with its own width gets the decoder's text. The result itself never changes, so a JSON answer doesn't either."""
    monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_SHORT_FORMS", on)
    result = {"segments": [{"start": 0.0, "end": 1.0, "text": "i know"}], "language": "en"}
    assert layout_words.with_corrected_starts(result, params, "srt")["segments"][0]["text"] == text
    assert result["segments"][0]["text"] == "i know"
