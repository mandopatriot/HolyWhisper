"""SUBTITLE_REPAIR_SHORT_FORMS: bent short forms and a small "i" in English lines (modules/core/short_forms.py)."""

import pytest

from modules.core import config, config_subtitles, short_forms, subtitles


def _mended(text, language="en"):
    return short_forms.mended([{"start": 0.0, "end": 1.0, "text": text}], language)[0]["text"]


@pytest.mark.parametrize(
    ("written", "right"),
    [
        ("I don' t know", "I don't know"),
        ("Don t go", "Don't go"),
        ("We can' t, we won' t", "We can't, we won't"),
        ("It isn'nt so, he didnn't", "It isn't so, he didn't"),
        ("You don´t say, it´´s late", "You don't say, it's late"),
        ("Don''t. She''ll come", "Don't. She'll come"),
        ("so i said i'm here,\ni´ll go", "so I said I'm here,\nI'll go"),
        ('"i know," i\'ve said, "and i\'d go. i am"', '"I know," I\'ve said, "and I\'d go. I am"'),
        ("He ain t here, i’m sure", "He ain't here, I’m sure"),
    ],
)
def test_a_bent_form_gets_its_right_one(written, right):
    """Each has one."""
    assert _mended(written) == right


@pytest.mark.parametrize(
    "text",
    [
        "Don T. Smith can t it",  # a name, and a word of its own
        "won t",
        "goin' to the rock 'n' roll",
        "i.e. the wi-fi, part i-b",
        "He said 'to go'",
        'the letter "i", “i”, ‘i’ or (i)',
        "the i/o part, <i>",
        "you don t-shirts",
        "I don't know",
        "",
    ],
)
def test_nothing_else_is_touched(text):
    """The text stays."""
    assert _mended(text) == text


@pytest.mark.parametrize(
    ("line", "answer", "mends"),
    [("en", "it", True), ("it", "en", False), (None, "en", True), (None, "English", True), (None, "it", False), (None, None, False)],
)
def test_only_english_lines(line, answer, mends):
    """ "i" is a word in Italian. The line's own language counts first."""
    cue = {"text": "i know", "language": line} if line else {"text": "i know"}
    assert (short_forms.mended([cue], answer)[0]["text"] == "I know") is mends


def _srt(monkeypatch, on, **request):
    """An answer with a bent form in each of its two segments, written as SRT."""
    monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_SHORT_FORMS", on)
    monkeypatch.setattr(config, "SUBTITLE_PROMO_ENABLED", False)
    words = ["That's", "just", "it.", "i", "don'", "t", "want", "him", "to", "be", "a", "clerk."]
    said = [{"word": f" {word}", "start": at / 4, "end": at / 4 + 0.25} for at, word in enumerate(words)]
    segments = [
        {"start": said[a]["start"], "end": said[b - 1]["end"], "text": " ".join(words[a:b]), "words": said[a:b]}
        for a, b in ((0, 3), (3, 12))
    ]
    result = {"segments": segments, "language": "en"}
    written = subtitles.generate_srt(result, default_layout=True, **request)
    assert result["segments"][1]["text"] == "i don' t want him to be a clerk."
    return written


def test_a_mend_never_moves_a_time_or_a_break(monkeypatch):
    """With and without it the subtitle is the same but for the letters."""
    mended = _srt(monkeypatch, True)
    assert "I don't want" in mended
    assert mended.replace("I don't", "i don' t") == _srt(monkeypatch, False)


@pytest.mark.parametrize("request_", [{"max_line_width": 40}, {"highlight_words": True}])
def test_only_what_the_server_lays_out(monkeypatch, request_):
    """A client with its own width, or with words highlighted, gets the decoder's text."""
    assert _srt(monkeypatch, True, **request_) == _srt(monkeypatch, False, **request_)
