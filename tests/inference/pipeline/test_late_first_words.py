"""A line that faster-whisper's rule for the word after a pause started late starts where it was heard (pipeline/late_first_words.py)."""

import copy

import pytest

from modules.core import config, config_subtitles, engine_registry, utils
from modules.inference.pipeline import late_first_words, speech_starts

#: Two lines of an answer from an RTX 5080 (large-v3), and the detector's starts around them.
SECONDS = 120.0
STARTS = [96.288, 98.112, 99.136, 100.032, 101.184]
BEFORE = ("What's up?", [(97.89, 98.29), (98.29, 98.43)])
LATE = ("Uh, that's the train.", [(99.81, 100.21), (100.21, 100.61), (100.61, 100.67), (100.67, 100.91)])

_ALL = frozenset({"pauses", "hold", "fragments"})


@pytest.fixture(autouse=True)
def _own_request(monkeypatch):
    """Each test is its own request, with the shipped limits and no promo card."""
    limits = {"MIN_DURATION": 1.0, "MAX_CPS": 20.0, "MAX_DURATION": 5.0, "MIN_GAP": 0.084, "READABILITY": _ALL}
    for name, value in limits.items():
        monkeypatch.setattr(config_subtitles, f"SUBTITLE_{name}", value)
    monkeypatch.setattr(config, "SUBTITLE_PROMO_ENABLED", False)
    utils.THREAD_CONTEXT.reset()
    yield
    utils.THREAD_CONTEXT.reset()


def _answer(*lines, seconds=SECONDS):
    segments = [
        {
            "start": times[0][0],
            "end": times[-1][1],
            "text": text,
            "words": [{"word": f" {word}", "start": start, "end": end} for word, (start, end) in zip(text.split(), times)],
        }
        for text, times in lines
    ]
    return {"segments": segments, "video_duration_sec": seconds}


def _decoded_by(engine, starts=None, seconds=SECONDS + 0.031):
    """This request's decode ran on ``engine``, and its scan heard ``starts``. The detector fills its last step up."""
    speech_starts.begin(engine)
    if starts is not None:
        speech_starts.note((seconds, starts, []))


def _srt(answer):
    """What /asr writes."""
    return utils.generate_srt(late_first_words.for_layout(answer), default_layout=True, speech_starts=speech_starts.times())


def _times(answer):
    return [line for line in _srt(answer).splitlines() if "-->" in line]


def test_the_line_starts_where_somebody_was_heard_to_start():
    """0.3 s before the detector's start, since it hears speech that much late. The end stays where the reading time had put it."""
    text = "And gosh you could line two corridors with what I can't tell about swimming"
    line = (text, [(50.47, 50.87), (50.87, 51.27), *((51.27 + i * 0.215, 51.485 + i * 0.215) for i in range(12))])
    _decoded_by("", [47.264, 48.352, 49.824, 50.688, 55.296])
    assert _times(_answer(line)) == ["00:00:50,469 --> 00:00:54,219"]
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, [47.264, 48.352, 49.824, 50.688, 55.296])
    assert _times(_answer(line)) == ["00:00:49,524 --> 00:00:54,219"]


@pytest.mark.parametrize(("heard", "start"), [(48.9, "00:00:48,600"), (48.7, "00:00:50,000")], ids=["1.4 s before", "1.6 s before"])
def test_a_start_heard_long_before_the_first_word_belongs_to_another_sound(heard, start):
    """The detector missed the quiet beginning of the line itself, so its last start is some other sound's."""
    line = ("Well, that's the last of them.", [(50.0, 50.4), (50.4, 50.8), (50.8, 51.0), (51.0, 51.2), (51.2, 51.3), (51.3, 51.6)])
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, [heard, 53.0])
    assert _times(_answer(line))[0].startswith(start)


def test_the_line_before_makes_room():
    """ "Uh" was heard at 98.836 s. The line before is said by 98.43 s and was held until 99.052 s, so it goes off for that start."""
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, STARTS)
    assert _times(_answer(BEFORE, LATE)) == ["00:01:37,890 --> 00:01:38,751", "00:01:38,835 --> 00:01:41,099"]


def test_the_setting_switches_it_off(monkeypatch):
    """The line starts at its first word again, and the answer is handed on as it is."""
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, STARTS)
    monkeypatch.setattr(config_subtitles, "SUBTITLE_REPAIR_LATE_STARTS", False)
    answer = _answer(BEFORE, LATE)
    assert late_first_words.for_layout(answer) is answer
    assert _times(answer)[1].startswith("00:01:39,810")


def test_the_answer_itself_keeps_its_times():
    """The words of a JSON answer stay the library's, and the note for the layout isn't in it."""
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, STARTS)
    answer = _answer(BEFORE, LATE)
    kept = copy.deepcopy(answer)
    _srt(answer)
    assert answer == kept


@pytest.mark.parametrize("engine", [engine_registry.ENGINE_INTEL_WHISPER, engine_registry.ENGINE_PARAKEET, ""])
def test_other_engines_answers_stay_byte_for_byte(engine):
    """Their words come in fixed steps, so two first words of the same length are chance there."""
    lines = [("Good morning, everyone.", [(10.0, 10.48), (10.48, 10.96), (10.96, 11.6)]), BEFORE, LATE]
    _decoded_by(engine, [4.0, *STARTS])
    without = utils.generate_srt(_answer(*lines), default_layout=True, speech_starts=speech_starts.times())
    assert _srt(_answer(*lines)).encode() == without.encode()
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, [4.0, *STARTS])
    assert _srt(_answer(*lines)).encode() != without.encode()


@pytest.mark.parametrize(
    ("starts", "seconds"),
    [(None, 0.0), ([], SECONDS), (STARTS, 60.0), (STARTS, SECONDS - 0.5)],
    ids=["no scan (vad_filter=false and a named language)", "nothing heard", "only a part was scanned", "nearly all was scanned"],
)
def test_without_a_scan_of_the_whole_film_nothing_moves(starts, seconds):
    """A part's times count from its own beginning, so they say nothing about the film."""
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, starts, seconds)
    answer = _answer(BEFORE, LATE)
    assert late_first_words.for_layout(answer) is answer


@pytest.mark.parametrize(
    ("line", "starts"),
    [
        (("Uh, that's the train.", [(99.81, 100.21), (100.21, 100.58), (100.61, 100.67), (100.67, 100.91)]), STARTS),
        (("Uh, that's the train.", [(99.81, 100.09), (100.09, 100.37), (100.61, 100.67), (100.67, 100.91)]), STARTS),
        (("Uh?", [(99.81, 100.21)]), STARTS),
        (LATE, [96.288, 98.112, 100.032]),
    ],
    ids=["not the same length", "too short to have been cut", "one word", "nobody heard since the line before"],
)
def test_other_lines_stay(line, starts):
    """Without the mark, or without a start of speech since the segment before, the line starts at its first word."""
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, starts)
    assert _times(_answer(BEFORE, line))[1].startswith("00:01:39,810")


def test_a_start_heard_inside_the_line_before_is_that_lines():
    """Its speaker went on after a breath. The mark is on the segment, as the layout alone would mostly hide a wrong one."""
    long = ("What's up with you?", [(97.89, 98.29), (98.29, 98.43), (98.43, 99.2), (99.2, 99.4)])
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, STARTS)
    assert "heard_start" in late_first_words.for_layout(_answer(BEFORE, LATE))["segments"][1]
    assert "heard_start" not in late_first_words.for_layout(_answer(long, LATE))["segments"][1]


def test_segments_without_words_stay():
    """A segment that came back without word times has no mark."""
    _decoded_by(engine_registry.ENGINE_FASTER_WHISPER, STARTS)
    answer = {"segments": [{"start": 99.81, "end": 100.91, "text": "Uh, that's the train."}], "video_duration_sec": SECONDS}
    assert _times(answer)[0].startswith("00:01:39,810")
