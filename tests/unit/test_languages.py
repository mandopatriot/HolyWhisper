"""Tests for static language mapping helpers."""

import pytest

from modules.core import languages


def test_languages_contains_common_codes():
    """Language map should include common Whisper ISO codes."""
    assert languages.LANGUAGES["en"] == "English"
    assert languages.LANGUAGES["de"] == "German"
    assert "zh" in languages.LANGUAGES


@pytest.mark.parametrize("code", languages.LANGUAGES)
def test_every_language_has_a_three_letter_code(code):
    """Most of them were unknown ("fin", "ara", "nor"), and the request was detected instead of decoded in its language."""
    assert code == "haw" or code in languages.ISO_639_2_TO_1.values()
    assert languages.supported_code(code) == code


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        ("nor nob nb nb-NO", "no"),
        ("nno nn", "nn"),
        ("jav jv", "jw"),
        ("swe", "sv"),
        ("dan", "da"),
        ("ara", "ar"),
        ("hin", "hi"),
        ("ukr", "uk"),
        ("sqi alb", "sq"),
        ("hye arm", "hy"),
        ("eus baq", "eu"),
        ("mya bur", "my"),
        ("ces cze", "cs"),
        ("kat geo", "ka"),
        ("ell gre", "el"),
        ("isl ice", "is"),
        ("mkd mac", "mk"),
        ("mri mao", "mi"),
        ("msa may", "ms"),
        ("fas per", "fa"),
        ("ron rum", "ro"),
        ("slk slo", "sk"),
        ("bod tib", "bo"),
        ("cym wel", "cy"),
        ("und zxx mul gle", None),
    ],
)
def test_both_spellings_find_the_language(codes, expected):
    """ISO 639-2 has two codes for twenty languages, and a client may send either."""
    assert {languages.supported_code(code) for code in codes.split()} == {expected}
