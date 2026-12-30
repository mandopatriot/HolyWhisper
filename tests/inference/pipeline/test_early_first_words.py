"""A first word that faster-whisper left before a long silence goes back to its line (pipeline/early_first_words.py)."""

import copy

import pytest

from modules.api.routes import asr
from modules.core import config, config_subtitles, engine_registry, utils
from modules.inference.pipeline import late_first_words, speech_starts
from modules.inference.pipeline.speech_starts import STEP_SEC

SECONDS = 120.0
BEFORE = ("You can do better.", [(8.0, 8.3), (8.3, 8.5), (8.5, 8.7), (8.7, 9.2)])
#: The word before the silence and the rest of the line 30 s later, or 3 s later.
ALONE = ("I need the van on Sunday.", [(10.0, 10.3), (40.0, 40.3), (40.3, 40.4), (40.4, 40.8), (40.8, 40.9), (40.9, 41.4)])
EARLY = ("What am I to do?", [(10.0, 10.2), (13.2, 13.3), (13.3, 13.4), (13.4, 13.6), (13.6, 14.0)])
#: Somebody speaks until 9.2 s, and again from 13.4 s and from 40.2 s on.
VOICED = [(8.0, 9.2), (13.4, 14.0), (40.2, 41.4)]


@pytest.fixture(autouse=True)
def _own_request(monkeypatch):
    """Each test is its own request, with the shipped limits and no promo card."""
    limits = {"MIN_DURATION": 1.0, "MAX_CPS": 20.0, "MAX_DURATION": 5.0, "MIN_GAP": 0.084}
    for name, value in limits.items():
        monkeypatch.setattr(config_subtitles, f"SUBTITLE_{name}", value)
    monkeypatch.setattr(config, "SUBTITLE_PROMO_ENABLED", False)
    utils.THREAD_CONTEXT.reset()
    yield
    utils.THREAD_CONTEXT.reset()


def _segment(text, times):
    words = [{"word": f" {word}", "start": start, "end": end} for word, (start, end) in zip(text.split(), times)]
    return {"start": times[0][0], "end": times[-1][1], "text": text, "words": words}


def _answer(*lines, seconds=SECONDS):
    return {"segments": [_segment(*line) for line in lines], "video_duration_sec": seconds}


def _heard(voiced=tuple(VOICED), engine=engine_registry.ENGINE_FASTER_WHISPER, starts=(), seconds=SECONDS):
    """This request's decode ran on ``engine``, and its detector heard speech in these seconds."""
    speech_starts.begin(engine)
    speech_starts.note((seconds, list(starts), [[round(start / STEP_SEC), round(end / STEP_SEC)] for start, end in voiced]))


def _cues(answer):
    """What /asr writes, as (start, text)."""
    srt = utils.generate_srt(late_first_words.for_layout(answer), default_layout=True, speech_starts=speech_starts.times())
    blocks = [block.split("\n") for block in srt.strip().split("\n\n")]
    return [(lines[1][:12], " ".join(lines[2:])) for lines in blocks]


def test_a_word_alone_long_before_its_line_goes_back_to_it():
    """The word keeps its 0.3 s and ends where the second one starts."""
    _heard()
    assert _cues(_answer(BEFORE, ALONE)) == [("00:00:08,000", "You can do better."), ("00:00:39,700", "I need the van on Sunday.")]


def test_a_line_kept_whole_over_the_pause_starts_when_it_is_said():
    """Under 5 s the layout doesn't cut at the pause, so without the rule the whole line would come at 10.0 s."""
    _heard()
    assert _cues(_answer(BEFORE, EARLY))[1] == ("00:00:13,000", "What am I to do?")


def test_the_setting_switches_it_off(monkeypatch):
    """The answer goes on as it is, and the word stands by itself again."""
    _heard()
    monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_EARLY_STARTS", False)
    assert [text for _, text in _cues(_answer(BEFORE, ALONE))] == ["You can do better.", "I", "need the van on Sunday."]


def test_it_works_without_the_rule_for_late_lines(monkeypatch):
    """The two settings don't need each other."""
    _heard()
    monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_LATE_STARTS", False)
    assert _cues(_answer(BEFORE, EARLY))[1][0] == "00:00:13,000"


def test_the_rule_for_late_lines_leaves_a_moved_word_alone():
    """Two first words of the same length are its mark, and somebody was heard at 12.2 s. The word still starts right before the second."""
    line = ("What should we do?", [(10.0, 10.4), (13.2, 13.6), (13.6, 13.7), (13.7, 14.0)])
    _heard(starts=[12.2, 13.5])
    assert _cues(_answer(BEFORE, line))[1][0] == "00:00:12,799"


def test_the_answer_itself_keeps_its_times():
    """The words of a JSON answer stay the library's."""
    _heard()
    answer = _answer(BEFORE, ALONE, EARLY)
    kept = copy.deepcopy(answer)
    _cues(answer)
    assert answer == kept


@pytest.mark.parametrize("engine", [engine_registry.ENGINE_INTEL_WHISPER, engine_registry.ENGINE_PARAKEET, ""])
def test_other_engines_lines_stay(engine):
    """They don't map their words back over silences that were cut out."""
    _heard(engine=engine)
    assert _cues(_answer(BEFORE, EARLY))[1][0] == "00:00:10,000"


@pytest.mark.parametrize(("seconds", "voiced"), [(60.0, VOICED), (SECONDS, [])], ids=["only a part was scanned", "nobody was heard"])
def test_without_an_ear_for_the_whole_film_nothing_moves(seconds, voiced):
    """A part's times count from its own beginning."""
    _heard(voiced, seconds=seconds)
    answer = _answer(BEFORE, ALONE)
    assert late_first_words.for_layout(answer) is answer


@pytest.mark.parametrize(
    ("first", "pause", "moves"),
    [
        ("What", 3.0, True),
        ("What", 2.1, True),
        ("What", 1.9, False),
        ("Mr.", 3.0, True),
        ("Mrs.", 3.0, True),
        ("Ms.", 3.0, True),
        ("Dr.", 3.0, True),
        ("Marta,", 3.0, False),
        ("Marta,", 30.0, False),
        ("Stop!", 5.5, False),
        ("yeah", 5.5, False),
    ],
)
def test_only_a_word_without_a_mark_moves(first, pause, moves):
    """Somebody may well wait after a name, however long. After a full stop or a shout the sentence is over. Lowercase text has no marks."""
    second = 10.2 + pause
    _heard([(8.0, 9.2), (second + 0.2, second + 1.0)])
    line = (f"{first} is that you?", [(10.0, 10.2), (second, second + 0.2), (second + 0.2, second + 0.5), (second + 0.5, second + 1.0)])
    segments = late_first_words.for_layout(_answer(BEFORE, line))["segments"]
    assert segments[1]["start"] == pytest.approx(second - 0.2 if moves else 10.0)


@pytest.mark.parametrize(
    ("voiced", "moves"),
    [
        ([(10.0, 10.2), (13.4, 14.0)], False),
        ([(10.0, 10.12), (13.4, 14.0)], False),
        ([(10.0, 10.06), (13.4, 14.0)], True),
        ([(10.2, 10.6), (13.4, 14.0)], False),
        ([(10.55, 11.0), (13.4, 14.0)], True),
        ([(15.5, 16.0)], True),
        ([(15.9, 16.5)], False),
    ],
    ids=[
        "somebody says the word",
        "somebody is heard for a little more than half of it",
        "the end of another sound reaches into 30% of it",
        "the detector hears the word late",
        "somebody speaks only after it",
        "the second word is heard 2.3 s late",
        "nobody says the second word",
    ],
)
def test_the_detector_has_to_agree(voiced, moves):
    """The word stands from 10.0 to 10.2 s and the second one starts at 13.2 s. Heard at both places or at neither, the word stays."""
    _heard([(8.0, 9.2), *voiced])
    start = late_first_words.for_layout(_answer(BEFORE, EARLY))["segments"][1]["start"]
    assert start == pytest.approx(13.0 if moves else 10.0)


def test_a_long_word_that_was_heard_stays():
    """Under half of a second-long word can still be somebody who says it."""
    line = ("Well that is all.", [(10.0, 11.0), (14.0, 14.2), (14.2, 14.4), (14.4, 15.0)])
    _heard([(8.0, 9.2), (10.0, 10.45), (14.1, 15.0)])
    assert late_first_words.for_layout(_answer(BEFORE, line))["segments"][1]["start"] == 10.0


def test_a_word_without_a_length_goes_to_the_start_of_the_second():
    """faster-whisper gives some words the same start and end."""
    line = ("What am I to do?", [(10.0, 10.0), *EARLY[1][1:]])
    _heard()
    moved = late_first_words.for_layout(_answer(BEFORE, line))["segments"][1]
    assert (moved["start"], moved["words"][0]["start"], moved["words"][0]["end"]) == (13.2, 13.2, 13.2)
    assert _cues(_answer(BEFORE, line))[1] == ("00:00:13,199", "What am I to do?")


@pytest.mark.parametrize("fmt", ["srt", "vtt"])
@pytest.mark.parametrize("own", [{"max_line_width": 42}, {"subtitle_highlight_words": True}], ids=["own width", "highlighted words"])
def test_a_client_with_its_own_layout_gets_the_engines_times(monkeypatch, own, fmt):
    """The same text with the setting on and off."""
    texts = []
    for on in (True, False):
        monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_EARLY_STARTS", on)
        _heard()
        params = {"output_format": fmt, "word_timestamps": True, **own}
        texts.append(asr.build_response({**_answer(BEFORE, ALONE), "language": "en"}, params, {}, "/films/film.mkv", 0.0).body)
    assert texts[0] == texts[1]


def test_the_word_does_not_go_into_the_line_before():
    """The line before ends at 13.1 s here, so the word gets only the 0.1 s after that."""
    _heard()
    before = ("You can do better.", [(8.0, 8.3), (8.3, 8.5), (8.5, 8.7), (12.6, 13.1)])
    moved = late_first_words.for_layout(_answer(before, EARLY))["segments"][1]
    assert (moved["start"], moved["words"][0]["end"]) == (13.1, 13.2)


def test_a_line_before_that_reaches_the_second_word_keeps_it_where_it_is():
    """There's no room for the word then."""
    _heard()
    before = ("You can do better.", [(8.0, 8.3), (8.3, 8.5), (8.5, 8.7), (12.6, 13.3)])
    assert late_first_words.for_layout(_answer(before, EARLY))["segments"][1]["start"] == 10.0


def test_segments_without_words_stay():
    """A segment that came back without word times, or with one word, has nothing to move."""
    _heard()
    lines = [{"start": 10.0, "end": 14.0, "text": "What am I to do?"}, _segment("What?", [(20.0, 20.4)])]
    assert late_first_words.for_layout({"segments": lines, "video_duration_sec": SECONDS})["segments"] == lines
