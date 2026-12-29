"""INTEL-WHISPER: a line whose start or first word was timed after it was said starts where it was heard (pipeline/intel_first_words.py)."""

import copy

import pytest

from modules.core import config_subtitles, engine_registry, utils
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
