"""The rule ``phrases``: words at the end of a segment go to the phrase the next one goes on with (modules/core/subtitle_phrases.py)."""

import pytest

from modules.core import config_subtitles, subtitle_layout
from modules.core.subtitle_times import HEARD_START

_ALL = frozenset({"pauses", "hold", "fragments", "phrases"})


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """The shipped limits, with every rule on."""
    limits = {"MIN_DURATION": 1.0, "MAX_CPS": 20.0, "MAX_DURATION": 5.0, "MIN_GAP": 0.084, "READABILITY": _ALL}
    for name, value in limits.items():
        monkeypatch.setattr(config_subtitles, f"SUBTITLE_{name}", value)


def _segment(start, text, step=0.4, **more):
    """A segment whose words follow each other every ``step`` seconds."""
    words = [{"word": f" {word}", "start": start + at * step, "end": start + (at + 1) * step} for at, word in enumerate(text.split())]
    return {"start": start, "end": words[-1]["end"], "text": text, "words": words, **more}


def _cues(*segments, max_lines=2, language="en"):
    cues = subtitle_layout.lay_out([dict(segment) for segment in segments], max_line_width=42, max_lines=max_lines, language=language)
    assert not [key for cue in cues for key in cue if key.startswith("layout_") or key in (HEARD_START, "last_word_end")]
    return [dict(cue) for cue in cues]


def _texts(*segments, **more):
    return [cue["text"].replace("\n", " ") for cue in _cues(*segments, **more)]


#: Ends in the middle of a phrase, and what goes on after it.
_BOAT, _REST = "I told him that we would paint the", "old boat tomorrow with him."


def test_words_go_to_the_phrase_they_belong_to():
    """ "the" shows when it's said, with the rest. The cue it leaves ends with its own last word, a moment before the next one."""
    first, second = _cues(_segment(10.0, _BOAT), _segment(13.2, _REST))
    assert first["text"].replace("\n", " ") == "I told him that we would paint"
    assert second["text"].replace("\n", " ") == "the old boat tomorrow with him."
    assert (first["start"], first["end"], second["start"], second["end"]) == (10.0, 12.716, 12.8, 15.5)


def test_the_first_word_of_the_next_sentence_goes_with_it():
    """It's a sentence end that makes the best break."""
    assert _texts(_segment(10.0, "They came home late last night. She"), _segment(12.8, "was already asleep by then.")) == [
        "They came home late last night.",
        "She was already asleep by then.",
    ]


def test_a_short_cue_goes_whole():
    """It starts where it did, and never before its segment: a word can be timed a little earlier."""
    early = _segment(10.0, "We left the")
    early["words"][0]["start"] = 9.9
    (cue,) = _cues(early, _segment(11.2, "house at noon."))
    assert (cue["text"], cue["start"]) == ("We left the house at noon.", 10.0)


def test_a_whole_cue_keeps_where_it_was_heard():
    """A start the repair of late starts found goes along."""
    (cue,) = _cues(_segment(10.0, "We left the", heard_start=9.4), _segment(11.2, "house at noon."))
    assert cue["start"] == 9.4


def _untouched(*segments):
    """Whether the cues are the ones without the rule."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config_subtitles, "SUBTITLE_READABILITY", _ALL - {"phrases"})
        without = _cues(*segments)
    return _cues(*segments) == without


@pytest.mark.parametrize(
    "segments",
    [
        [_segment(10.0, _BOAT + " wall."), _segment(13.6, _REST)],  # a sentence end
        [_segment(10.0, _BOAT), _segment(14.2, _REST)],  # a pause of a second
        [_segment(10.0, _BOAT), _segment(13.1, _REST)],  # they overlap by 0.1 s
        [_segment(10.0, _BOAT), _segment(13.2, "Marta said so yesterday to him.")],  # a capital: a new sentence, or a name
        [_segment(10.0, "Listen to me"), _segment(11.2, "I must go home now.")],  # "I" can start one too, so a whole cue stays
        [_segment(10.0, _BOAT, sung=True), _segment(13.2, _REST)],
        [_segment(10.0, _BOAT, language="en"), _segment(13.2, _REST, language="de")],  # a film in two languages
        [_segment(10.0, _BOAT, language="de"), _segment(13.2, _REST, language="de")],
        [_segment(10.0, "They came to the \u6f22 and the"), _segment(12.9, _REST)],  # a text that breaks elsewhere than at its spaces
        [_segment(10.0, _BOAT), _segment(13.2, "-Marta said so yesterday to him.")],
        [_segment(10.0, _BOAT), _segment(13.2, "\u201cMarta said so\u201d yesterday to him.")],
        [_segment(10.0, _BOAT), _segment(13.2, "- Marta said so yesterday to him.")],  # the sign is a word of its own
        [_segment(10.0, _BOAT), _segment(13.2, "- what did you say to him?")],  # somebody else speaks
        [_segment(10.0, _BOAT), _segment(13.2, "-what did you say to him?")],
        [_segment(10.0, _BOAT), _segment(13.2, "\u266a stay close to me tonight \u266a")],
        [_segment(10.0, _BOAT), _segment(13.2, "(laughs) old boat tomorrow with him.")],
        [_segment(10.0, _BOAT), _segment(13.2, "\u266a")],
        [_segment(10.0, "Come back to me. \u266a"), _segment(12.1, "stay close to me tonight.")],  # a note belongs to its line
        [_segment(10.0, _BOAT), _segment(13.2, _REST) | {"start": 14.0, "end": 16.0}],  # put later than its words on purpose
        [_segment(10.0, _BOAT), _segment(13.2, _REST, language="de")],
        [_segment(10.0, _BOAT), _segment(13.2, _REST, heard_start=13.0)],  # its start was put right already
        [_segment(10.0, "We went and painted"), _segment(11.6, "boats and then houses.")],  # no place is much better
        [_segment(10.0, _BOAT) | {"words": []}, _segment(13.2, _REST)],  # nothing says when a word is said
        [_segment(10.0, _BOAT), _segment(13.2, _REST) | {"words": None}],
        [_segment(10.0, _BOAT), {"start": 13.2, "end": 14.0, "text": " "}],
    ],
)
def test_other_ends_stay(segments):
    """The cues are the same as without the rule."""
    assert _untouched(*segments)


def test_lines_that_name_the_same_language_go_together():
    """Each line of an answer names its language when that's asked for."""
    both = [_segment(10.0, _BOAT, language="en"), _segment(13.2, _REST, language="en")]
    assert _texts(*both)[1] == "the old boat tomorrow with him."
    assert [cue["language"] for cue in _cues(*both)] == ["en", "en"]


def test_the_cue_that_is_left_goes_off_after_its_own_last_word():
    """0.3 s after it, though the word that moved is said only 1.1 s later."""
    before = _segment(10.0, _BOAT)
    before["words"][-1] |= {"start": 13.9, "end": 14.0}
    before["end"] = 14.0
    first, second = _cues(before, _segment(14.0, _REST))
    assert (first["end"], second["start"]) == (13.1, 13.9)


def test_the_cue_that_is_left_never_ends_before_it_starts():
    """Its words can be timed before the segment begins."""
    before = _segment(10.0, "They came home late last night. She")
    for at, word in enumerate(before["words"][:-1]):
        word |= {"start": 9.0 + at / 10, "end": 9.1 + at / 10}
    first, second = _cues(before, _segment(12.8, "was already asleep by then."))
    assert first["start"] == 10.0 and first["end"] > 11.0 and second["start"] == 12.4


@pytest.mark.parametrize("start", [10.0, 44.410000000000004])
def test_the_two_cues_never_change_places(start):
    """All words of a segment can be timed before it begins, also the one that moves. A start isn't always a round number."""
    before = _segment(start, "They came home late last night. She")
    for at, word in enumerate(before["words"]):
        word |= {"start": start - 1 + at / 10, "end": start - 0.9 + at / 10}
    texts = _texts(before, _segment(start + 0.2, "was already asleep by then."))
    assert " ".join(texts).split() == "They came home late last night. She was already asleep by then.".split()


def test_a_whole_cue_stays_when_it_would_lose_its_heard_start():
    """From there to the end of the next one it's over 5 s. Only its last word goes."""
    first, second = _cues(_segment(10.0, "Listen, my", heard_start=8.6), _segment(10.9, "brother never came home.", step=1.0))
    assert (first["text"], first["start"], second["text"]) == ("Listen,", 8.6, "my brother never came home.")


def test_what_is_left_stays_up_long_enough():
    """ "Yes." alone would be a flash of 0.1 s, and the whole cue doesn't fit into the next one."""
    after = "you never listen to me when we have to talk about the money that we have lost."
    assert _untouched(_segment(10.0, "Yes. But", step=0.2), _segment(10.5, after, step=0.27))


def test_a_word_timed_too_early_cuts_nothing_off():
    """The line before would go off with "the" at 11.5, while it's still said. Together with "paint" it can go."""
    before = _segment(10.0, _BOAT)
    before["words"][-1] |= {"start": 11.5, "end": 12.9}
    first, second = _cues(before, _segment(13.2, _REST))
    assert (first["text"], first["end"], second["start"]) == ("I told him that we would", 12.316, 12.4)


def test_a_long_segment_gives_and_takes_words():
    """Its last cue gives the words, its first one takes them, and each keeps the times of its own."""
    long = (
        "we walked along the river until the sun went down behind the hills. Then we sat in the grass and told him that we would paint the"
    )
    cues = _cues(_segment(1.0, "He said that when the"), _segment(3.1, long, step=0.3), _segment(11.3, _REST))
    assert (cues[0]["text"], cues[1]["start"], cues[-1]["start"]) == ("He said that", 2.2, 10.9)
    assert cues[1]["text"].startswith("when the we walked") and cues[-1]["text"].startswith("the old boat")


def test_a_cue_that_took_words_can_give_some():
    """The times go with the words."""
    river = _segment(12.1, "house and then went down to the river with my")
    brother = _segment(16.2, "brother and his dog early this morning.", step=0.3)
    cues = _cues(_segment(10.0, "I think he left the"), river, brother)
    assert [cue["start"] for cue in cues] == [10.0, 11.6, 15.3]
    assert cues[1]["text"] == "the house and then went down to the river"


def test_three_words_go_and_four_stay():
    """Further back it isn't the end of a phrase any more."""
    after = _segment(13.0, "painted boats all day.")
    three, four = (_texts(_segment(10.0, f"They came home. {end}"), after) for end in ("She and my", "She and by the"))
    assert three[1].startswith("She and my") and four[1].startswith("and by the")


def test_a_sung_line_leaves_room_for_its_notes():
    """The two marks are part of the line's width."""
    before, after = "We looked at it and we will paint the", "old so comes away all and red again winter know sail tomorrow morning"
    assert _texts(_segment(10.0, before, step=0.3), _segment(12.8, after, step=0.3))[1].startswith("the old")
    assert _untouched(_segment(10.0, before, step=0.3, sung=True), _segment(12.8, after, step=0.3, sung=True))
    short = _segment(12.8, "old boats harbour well in winter again", step=0.3, sung=True)
    assert _cues(_segment(10.0, before, step=0.3, sung=True), short)[1]["text"] == "the old boats harbour well\nin winter again"


def test_the_rule_can_be_left_out(monkeypatch):
    """The other three rules stay on without it."""
    monkeypatch.setattr(config_subtitles, "SUBTITLE_READABILITY", _ALL - {"phrases"})
    assert _texts(_segment(10.0, _BOAT), _segment(13.2, _REST)) == [_BOAT, _REST]


def test_before_i_a_phrase_still_goes():
    """Its capital says nothing."""
    assert _texts(_segment(10.0, "They came home late last night. But"), _segment(12.8, "I was already asleep by then."))[1][:5] == "But I"


@pytest.mark.parametrize(
    ("step", "rest"),
    [
        (0.3, "old wooden fishing boat of my grandfather and later the whole garden fence."),  # 75 letters: two lines hold no more
        (0.98, "old boat tomorrow with him."),  # 4.9 s: with one word more it lasts too long
    ],
)
def test_a_cue_that_is_full_takes_no_more(step, rest):
    """Neither in letters nor in seconds."""
    assert _untouched(_segment(10.0, _BOAT), _segment(13.2, rest, step=step))


def test_text_without_spaces_stays():
    """What the break rules know are words."""
    assert _untouched(_segment(10.0, "我们把"), _segment(10.4, "旧船涂好了"))


def test_nothing_is_lost_over_many_segments():
    """Words can move at every end, and none is lost, doubled or out of order."""
    lines = ["We left the", "house and went to", "the river. My", "brother had the", "keys to a", "boat there. It", "was very old."]
    segments, at = [], 10.0
    for line in lines:
        segments.append(_segment(at, line))
        at = segments[-1]["end"] + 0.1
    texts = _texts(*segments)
    assert " ".join(texts) == " ".join(lines)
    assert texts[-1] == "It was very old."


def test_a_word_said_before_its_line_was_to_start_stays():
    """The line starts at its first word at 10.0, its segment at 11.2. "But" can't show at 11.0 with the next one, only at 11.2."""
    before = _segment(10.0, "Come home. But", heard_start=10.0) | {"start": 11.2, "end": 11.5}
    before["words"][-1] |= {"start": 11.0, "end": 11.4}
    after = _segment(12.35, "the boat is gone.", step=0.8)
    assert _untouched(before, after)
