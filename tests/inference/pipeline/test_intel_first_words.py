"""INTEL-WHISPER: a line whose start or first word was timed after it was said starts where it was heard (pipeline/intel_first_words.py)."""

import copy

import pytest

from modules.core import config_subtitles, engine_registry, utils
from modules.core.subtitle_times import HEARD_START
from modules.inference.pipeline import late_first_words, speech_starts

SECONDS = 60.0
INTEL = engine_registry.ENGINE_INTEL_WHISPER


@pytest.fixture(autouse=True)
def _own_request():
    """Each test is its own request."""
    utils.THREAD_CONTEXT.reset()
    yield
    utils.THREAD_CONTEXT.reset()


def _segment(start, *words):
    """A segment with its own start, and ``(text, start, end)`` for each word."""
    spoken = [{"word": f" {text}", "start": begin, "end": end} for text, begin, end in words]
    return {"start": start, "end": words[-1][2], "text": "".join(word["word"] for word in spoken), "words": spoken}


def _laid(*segments, starts=(), voiced=(), engine=INTEL, seconds=SECONDS):
    """``(segment start, first word's start)`` of each segment as the layout gets it. ``voiced`` in seconds."""
    speech_starts.begin(engine)
    speech_starts.note((seconds, list(starts), [[round(low / 0.032), round(high / 0.032)] for low, high in voiced]))
    answer = {"segments": list(segments), "video_duration_sec": SECONDS}
    before = copy.deepcopy(answer)
    out = late_first_words.for_layout(answer)
    assert answer == before, "the JSON answer keeps its times"
    return [(segment["start"], segment["words"][0]["start"]) for segment in out["segments"]]


#: "Oh," is said, a pause, and the word was put after it.
ALONE = _segment(10.0, ("Oh,", 11.4, 11.6), ("look", 11.6, 11.8), ("at", 11.8, 11.9), ("that.", 11.9, 12.2))
#: The segment starts on a whole second, its first word was said before.
EARLY_WORD = _segment(11.0, ("So", 10.2, 10.4), ("you're", 10.4, 10.7), ("never", 10.7, 11.0), ("tired", 11.0, 11.4))


def test_the_setting_switches_both_off(monkeypatch):
    """Both lines are repaired by default, and stay as the engine timed them without it."""
    heard = {"starts": [10.25], "voiced": [(10.2, 11.0)]}
    late = [(ALONE["start"], ALONE["words"][0]["start"]), (EARLY_WORD["start"], EARLY_WORD["words"][0]["start"])]
    assert [_laid(line, **heard)[0] for line in (ALONE, EARLY_WORD)] == [(10.0, 10.0), (10.2, 10.2)]
    monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_LATE_STARTS", False)
    assert [_laid(line, **heard)[0] for line in (ALONE, EARLY_WORD)] == late


def test_a_first_word_said_alone_goes_back_to_its_segments_start():
    """Speech was heard to start there. The detector is 0.25 s late."""
    assert _laid(ALONE, starts=[10.4, 11.7]) == [(10.0, 10.15)]


@pytest.mark.parametrize(
    ("segment", "starts"),
    [
        (ALONE, []),
        (ALONE, [10.9]),
        (ALONE, [11.5]),
        (_segment(10.0, ("Oh", 11.4, 11.6), ("look", 11.6, 11.8)), [10.4]),
        (_segment(10.0, ("Oh,", 10.3, 10.5), ("look", 10.5, 10.8)), [10.3]),
        (_segment(10.0, ("Oh.", 11.4, 11.6)), [10.4]),
    ],
    ids=["nothing heard", "heard too late", "heard at the word itself", "not said alone", "not late", "the only word"],
)
def test_a_first_word_stays_otherwise(segment, starts):
    """Each condition by itself."""
    assert _laid(segment, starts=starts) == [(segment["start"], segment["words"][0]["start"])]


def test_a_first_word_never_goes_into_the_segment_before_it():
    """A segment can begin while another voice still speaks, and that line has to stay up until its last word."""
    before = _segment(8.0, ("Give", 8.0, 8.4), ("me", 8.4, 8.5), ("the", 8.5, 8.6), ("soup", 8.6, 10.2), ("first.", 10.2, 10.9))
    assert _laid(before, ALONE, starts=[10.4])[1] == (10.0, 11.4)


def test_a_segment_starts_at_a_first_word_that_was_said_before_it():
    """Somebody speaks for at least six tenths of the time between the two."""
    assert _laid(EARLY_WORD, voiced=[(10.2, 11.5)]) == [(10.2, 10.2)]
    assert _laid(EARLY_WORD, voiced=[(10.45, 11.5)]) == [(10.2, 10.2)]


@pytest.mark.parametrize("voiced", [[], [(10.7, 11.5)], [(8.0, 10.1), (11.1, 12.0)]], ids=["silence", "less than that", "speech beside it"])
def test_a_segment_keeps_its_start_over_silence(voiced):
    """The word's time is wrong then, not the segment's."""
    assert _laid(EARLY_WORD, voiced=voiced) == [(11.0, 10.2)]


def test_a_segment_never_starts_before_the_last_word_of_the_one_before():
    """That line would go off while its last word is said."""
    before = _segment(9.0, ("Him", 9.0, 9.4), ("again?", 9.4, 10.3))
    assert _laid(before, EARLY_WORD, voiced=[(9.0, 11.5)])[1] == (11.0, 10.2)


@pytest.mark.parametrize("engine", [engine_registry.ENGINE_FASTER_WHISPER, engine_registry.ENGINE_PARAKEET, ""])
def test_only_intel_whispers_answers_are_looked_at(engine):
    """The others time their first words in another way."""
    assert _laid(ALONE, EARLY_WORD, starts=[10.4], voiced=[(10.2, 11.5)], engine=engine) == [(10.0, 11.4), (11.0, 10.2)]


def test_the_times_of_a_part_are_not_the_films():
    """A scan of another length counts from another beginning."""
    assert _laid(ALONE, EARLY_WORD, starts=[10.4], voiced=[(10.2, 11.5)], seconds=30.0) == [(10.0, 11.4), (11.0, 10.2)]


def test_segments_without_words_are_left_alone():
    """INTEL_WORD_TIMESTAMPS is off, or a segment lost its words."""
    speech_starts.begin(INTEL)
    speech_starts.note((SECONDS, [10.4], [[0, 1000]]))
    segments = [{"start": 1.0, "end": 2.0, "text": "Hi"}, {"start": 3.0, "end": 4.0, "text": "Ho", "words": None}]
    answer = {"segments": segments, "video_duration_sec": SECONDS}
    assert late_first_words.for_layout(answer)["segments"] == answer["segments"]


@pytest.mark.parametrize(("word", "goes_back"), [(11.4, True), (11.6, False)])
def test_a_first_word_goes_back_by_at_most_a_second_and_a_half(word, goes_back):
    """1.4 s before the word a voice began, and in the other case 1.6 s."""
    segment = _segment(10.0, ("Oh,", word, word + 0.2), ("look", word + 0.2, word + 0.4))
    assert _laid(segment, starts=[10.25]) == [(10.0, 10.0 if goes_back else word)]


@pytest.mark.parametrize(("word", "goes_back"), [(9.6, True), (9.4, False)])
def test_a_segment_goes_back_by_at_most_a_second_and_a_half(word, goes_back):
    """Its first word was said 1.4 s before it, and in the other case 1.6 s. Somebody speaks all the time."""
    segment = _segment(11.0, ("So", word, 10.4), ("you're", 10.4, 11.4))
    assert _laid(segment, voiced=[(9.0, 11.5)]) == [(word if goes_back else 11.0, word)]


#: A line heard to start at 20.0 that was timed to 21.0, and lines ahead of it that a floor of their last word alone lets it pass.
LATE_LINE = _segment(21.0, ("So", 20.2, 20.4), ("you're", 20.4, 20.7), ("never", 20.7, 21.0), ("tired", 21.0, 21.4))
AHEAD = [
    pytest.param({"start": 19.0, "end": 20.9, "text": " Hm.", "words": []}, id="no words"),
    pytest.param(_segment(20.8, ("Hm.", 19.0, 19.4)), id="its words lie before its own start"),
]


@pytest.mark.parametrize("ahead", AHEAD)
def test_a_line_never_moves_ahead_of_the_one_before_it(ahead):
    """Their texts would swap in the subtitle."""
    speech_starts.begin(INTEL)
    speech_starts.note((SECONDS, [20.25], [[round(20.2 / 0.032), round(21.0 / 0.032)]]))
    out = late_first_words.for_layout({"segments": [ahead, LATE_LINE], "video_duration_sec": SECONDS})
    first, second = out["segments"]
    assert second["start"] >= first["start"]
    assert second["start"] >= (first["end"] if not first["words"] else first["start"])


#: "Well," is said, a pause, and the decoder put the word right before the second one.
GLUED = _segment(11.7, ("Well,", 11.7, 11.9), ("I", 11.9, 12.0), ("don't.", 12.0, 12.4))
#: Speech before the pause without a word of ours, and the line's own speech.
SAID_BEFORE = [(10.25, 10.6), (11.95, 12.5)]


def _heard(*segments, voiced=(), engine=INTEL, seconds=SECONDS):
    """The ``HEARD_START`` of each segment, rounded, or None. No segment and no word moves."""
    speech_starts.begin(engine)
    speech_starts.note((seconds, [], [[round(low / 0.032), round(high / 0.032)] for low, high in voiced]))
    answer = {"segments": list(segments), "video_duration_sec": SECONDS}
    out = late_first_words.for_layout(answer)["segments"]
    assert [{key: value for key, value in segment.items() if key != HEARD_START} for segment in out] == list(segments)
    return [round(segment[HEARD_START], 1) if HEARD_START in segment else None for segment in out]


def test_a_line_starts_at_speech_that_got_no_word():
    """The detector heard the word before the pause, 0.25 s after it began."""
    assert _heard(GLUED, voiced=SAID_BEFORE) == [10.0]


@pytest.mark.parametrize(
    ("words", "voiced"),
    [
        pytest.param((("Well", 11.7, 11.9), ("I", 11.9, 12.4)), SAID_BEFORE, id="no mark after the word"),
        pytest.param((("Well,", 11.7, 11.9), ("I", 12.0, 12.4)), SAID_BEFORE, id="a gap after the word"),
        pytest.param((("Well.", 11.7, 11.9),), SAID_BEFORE, id="no second word"),
        pytest.param((("Well,", 11.7, 11.9), ("I", 11.9, 12.4)), [(11.95, 12.5)], id="no speech before it"),
        pytest.param((("Well,", 11.7, 11.9), ("I", 11.9, 12.4)), [(10.25, 12.5)], id="speech goes on to the word"),
        pytest.param((("Well,", 11.7, 11.9), ("I", 11.9, 12.4)), [(8.9, 9.3), (11.95, 12.5)], id="over 3 s before it"),
        pytest.param((("Mr.", 11.7, 11.9), ("Fox,", 11.9, 12.4)), SAID_BEFORE, id="a title"),
        pytest.param((("-", 11.7, 11.9), ("I", 11.9, 12.4)), SAID_BEFORE, id="a mark by itself"),
    ],
)
def test_a_line_stays_without_every_sign(words, voiced):
    """One sign that's missing is enough."""
    assert _heard(_segment(11.7, *words), voiced=voiced) == [None]


def test_the_nearest_speech_counts():
    """Two sounds before the word: the line goes back to the later one."""
    assert _heard(GLUED, voiced=[(9.25, 9.5), *SAID_BEFORE]) == [10.0]


@pytest.mark.parametrize(("heard_from", "heard"), [(9.05, 8.8), (8.85, None)])
def test_a_line_goes_back_by_three_seconds_at_most(heard_from, heard):
    """Counted from the word, which is at 11.7."""
    assert _heard(GLUED, voiced=[(heard_from, 9.4), (11.95, 12.5)]) == [heard]


def test_words_far_before_their_segment_dont_move_its_line():
    """The line would come up by the whole distance too early."""
    assert _heard(GLUED | {"start": 14.0}, voiced=SAID_BEFORE) == [None]


def test_a_short_silence_is_part_of_the_speech():
    """The voice goes on behind it, so the line starts where it began."""
    assert _heard(GLUED, voiced=[(10.25, 10.5), (10.7, 11.0), (11.95, 12.5)]) == [10.0]


@pytest.mark.parametrize(
    ("segment", "right"),
    [
        pytest.param(ALONE, (10.0, 10.15), id="its first word went back to its start"),
        pytest.param(_segment(11.0, ("So,", 10.2, 10.4), ("you're", 10.4, 11.4)), (10.2, 10.2), id="it starts at its first word now"),
    ],
)
def test_a_line_that_was_put_right_stays(segment, right):
    """There's another sound before it, and that isn't its first word."""
    voiced = [(8.0, 8.5), (10.4, 11.3), (11.7, 12.3)]
    assert _laid(segment, starts=[8.0, 10.4, 11.7], voiced=voiced) == [right]
    laid = late_first_words.for_layout({"segments": [segment], "video_duration_sec": SECONDS})["segments"]
    assert HEARD_START not in laid[0]


@pytest.mark.parametrize(("last_word_ends", "heard"), [(10.0, 10.0), (10.2, None)])
def test_a_line_isnt_heard_before_the_last_word_ahead_of_it(last_word_ends, heard):
    """That speech is the line before's."""
    ahead = _segment(9.0, ("Go", 9.0, 9.5), ("on.", 9.5, last_word_ends))
    assert _heard(ahead, GLUED, voiced=[(9.2, 9.8), *SAID_BEFORE]) == [None, heard]


@pytest.mark.parametrize(("word", "heard"), [(10.9, None), (10.2, 10.2), (9.6, 9.6), (9.4, None)])
def test_a_line_starts_at_its_first_word(word, heard):
    """The segment starts at 11.0 and little speech lies between. 0.1 s is no difference, and 1.6 s is too far."""
    assert _heard(_segment(11.0, ("So", word, word + 0.1), ("you're", 11.0, 11.4)), voiced=[(10.9, 11.5)]) == [heard]


@pytest.mark.parametrize("voiced", [[(11.2, 11.5)], [(9.6, 10.1), (11.0, 11.5)]])
def test_a_line_stays_over_silence(voiced):
    """Nobody was heard between its first word and its start, so the word's time is wrong."""
    assert _heard(_segment(11.0, ("So", 10.2, 10.3), ("you're", 11.0, 11.4)), voiced=voiced) == [None]


def test_a_line_doesnt_start_at_a_word_before_the_last_one_ahead_of_it():
    """Somebody was heard before the segment, but its first word is timed into the line before."""
    ahead = _segment(9.0, ("Go", 9.0, 9.5), ("on.", 9.5, 10.6))
    line = _segment(11.0, ("So", 10.2, 10.3), ("you're", 11.0, 11.4))
    assert _heard(ahead, line, voiced=[(10.7, 10.9)]) == [None, None]


def test_a_line_starts_at_its_word_when_the_speech_before_isnt_its_own():
    """The sound without a word lies before the last word ahead. The line's own first word doesn't."""
    ahead = _segment(9.0, ("Go", 9.0, 9.5), ("on.", 9.5, 10.3))
    line = _segment(11.7, ("Well,", 11.0, 11.2), ("I", 11.2, 12.5))
    assert _heard(ahead, line, voiced=[(9.7, 10.2), (11.6, 12.5)]) == [None, 11.0]


@pytest.mark.parametrize(
    ("last_word_ends", "next_starts", "heard"),
    [
        pytest.param(11.5, 11.7, None, id="too short alone, the next line comes in its last word"),
        pytest.param(11.2, 11.7, 10.5, id="its last word is over by then"),
        pytest.param(12.0, 12.2, 10.5, id="long enough alone"),
    ],
)
def test_a_line_that_needs_the_next_one_stays_with_it(last_word_ends, next_starts, heard):
    """Alone it would go off before its last word is over."""
    line = _segment(11.0, ("It", 10.5, 11.0), ("was.", 11.0, last_word_ends))
    following = _segment(next_starts, ("It", next_starts, next_starts + 0.3), ("really", next_starts + 0.3, next_starts + 1.0))
    assert _heard(line, following, voiced=[(10.8, 11.5)]) == [heard, None]


def test_other_engines_and_a_part_of_the_audio_get_no_heard_start():
    """The signs are INTEL-WHISPER's, and a part's times count from its own beginning."""
    assert _heard(GLUED, voiced=SAID_BEFORE, engine=engine_registry.ENGINE_FASTER_WHISPER) == [None]
    assert _heard(GLUED, voiced=SAID_BEFORE, seconds=SECONDS / 2) == [None]
