"""intel_twice_redecode: a window that ran ahead of the speech, so the next one writes the same scene again."""

from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import intel_beam
from modules.inference.engines import intel_loop_redecode as loop
from modules.inference.engines import intel_twice_redecode as twice

RATE = 16000


def _chunk(start, end, text):
    return SimpleNamespace(start_ts=start, end_ts=end, text=text)


def _later(chunks, seconds):
    return [_chunk(c.start_ts + seconds, c.end_ts + seconds, c.text) for c in chunks]


BEFORE = [_chunk(0.0, 7.2, "The night shift starts at nine and nobody is late.")]
#: The lines before the scene, written early too.
AHEAD = [_chunk(8.0, 10.0, "Is he all right?"), _chunk(10.0, 12.0, "They took him upstairs."), _chunk(12.0, 14.0, "I can't say more.")]
FIRST = [_chunk(14.0, 16.0, "Where did you put the keys to the boat?"), _chunk(16.0, 18.0, "Anna, we have to leave the house now.")]
SECOND = [_chunk(18.0, 20.5, "Where did you put the keys to the boat?"), _chunk(20.5, 23.0, "Anna, we have to leave this house now.")]
AFTER = [_chunk(24.0, 25.4, "They are under the lamp.")]
WRITTEN = BEFORE + AHEAD + FIRST + SECOND + AFTER
#: The clip from 8 s to 18 s: the lines spoken there, on time.
HEARD = [_chunk(1.0, 2.2, "Is he all right?"), _chunk(4.0, 5.5, "They took him upstairs."), _chunk(7.0, 8.4, "I can't say more.")]
SCENE = "Where did you put the keys to the boat? Anna, we have to leave"


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for name in ("INTEL_TWICE_REDECODE", "INTEL_HOLE_REDECODE", "INTEL_LOOP_REDECODE", "INTEL_FLAT_REDECODE"):
        monkeypatch.setattr(config_intel, name, True)


def _repair(monkeypatch, written, heard, language="<|en|>", words=None, masked=False):
    """``(texts, starts, clips, result)`` of a chunk with ``written``, its clips decoded as ``heard`` (or raising it)."""
    clips = []

    def fake(_engine, audio, _gen_config):
        clips.append(len(audio) / RATE)
        if isinstance(heard, BaseException):
            raise heard
        return SimpleNamespace(chunks=heard, words=None, language="en")

    monkeypatch.setattr(intel_beam, "generate", fake)
    audio = np.full(60 * RATE, 0.1, dtype=np.float32)
    given = SimpleNamespace(chunks=written, words=words, language="en")
    result = loop.redecoded(SimpleNamespace(), audio, SimpleNamespace(hotwords=None, language=language), given, masked)
    return [c.text for c in result.chunks], [c.start_ts for c in result.chunks], clips, result


def _texts(*parts):
    return [chunk.text for part in parts for chunk in part]


def test_the_early_lines_are_replaced_by_what_is_heard_there(monkeypatch):
    """The first copy goes, the second stays where it was, and the lines before it come on time."""
    texts, starts, clips, _ = _repair(monkeypatch, WRITTEN, HEARD)
    assert texts == _texts(BEFORE, HEARD, SECOND, AFTER)
    assert starts == [0.0, 9.0, 12.0, 15.0, 18.0, 20.5, 24.0]
    assert clips == [10.0]  # up to the second copy, which the clip can't hear


@pytest.mark.parametrize("heard", [HEARD[:2], HEARD[1:], HEARD[:1] + HEARD[2:]])
def test_nothing_goes_when_the_clip_loses_one_of_the_other_lines(monkeypatch, heard):
    """The last, the first or the middle one."""
    assert _repair(monkeypatch, WRITTEN, heard)[0] == _texts(WRITTEN)


#: Derry Girls S01E01 as large-v3-turbo wrote it on the CPU (12-22): the next window starts at 24 s and skips what is said until 27 s.
AHEAD_OF_THE_CLIP = [
    _chunk(0.0, 5.0, "Well, I'm not being an individual on my own. You're not getting anything?"),
    _chunk(5.0, 11.0, "Aren't I doing this fast for Ethiopia? For Christ's sake, what is it with you in Africa?"),
    _chunk(11.0, 17.0, "Will you sponsor me? How much? Two pound. Two pound. Catch yourself on."),
    _chunk(17.0, 19.0, "What's happening over there is really lousy, Aaron."),
    _chunk(19.0, 22.0, "Father Conway showed us a video and there's this one wee fella, Kamal."),
    _chunk(22.0, 24.0, "He's only 10 pounds."),
    _chunk(24.0, 27.0, "He's only 10 pounds."),
    _chunk(27.0, 31.5, "video and there's this one wee fella, Kamal. He's only 10 and every morning. He walked"),
]


def test_a_line_said_after_the_clip_ends_is_not_lost(monkeypatch):
    """Never loosen this: the clip up to 24 s can't hear the lines at 24 to 27 s, and only the early copy has them."""
    heard = [
        _chunk(2.0, 13.0, "Well, I'm not being an individual on my own."),
        _chunk(13.0, 17.0, "You not getting anything? Aren't I doing this fast for Ethiopia?"),
        _chunk(17.0, 20.0, "For Christ's sake, what is it with you in Africa? Will you sponsor me?"),
        _chunk(20.0, 24.0, "How much? Two pound. Two pound? Catch yourself on."),
    ]
    texts, _, clips, _ = _repair(monkeypatch, AHEAD_OF_THE_CLIP, heard)
    assert texts == _texts(AHEAD_OF_THE_CLIP)
    assert clips == [24.0]


def test_words_before_the_copy_in_its_own_line_have_to_be_heard(monkeypatch):
    """The copy starts in the middle of a line."""
    line = _chunk(14.0, 16.0, "I told you so. Where did you put the keys to the boat?")
    written = AHEAD + [line] + FIRST[1:] + SECOND
    assert _repair(monkeypatch, written, HEARD)[0] == _texts(written)
    heard = HEARD + [_chunk(8.6, 9.4, "I told you so.")]
    assert _repair(monkeypatch, written, heard)[0] == _texts(heard, SECOND)


def test_a_scene_said_twice_stays(monkeypatch):
    """The clip says the words as well, so both are real, and nothing at all changes."""
    texts, starts, clips, _ = _repair(monkeypatch, WRITTEN, HEARD + [_chunk(8.4, 10.0, SCENE)])
    assert (texts, starts) == (_texts(WRITTEN), [c.start_ts for c in WRITTEN])
    assert len(clips) == 1


def test_a_clip_that_goes_quiet_takes_nothing_away(monkeypatch):
    """Never loosen this: the lines before the scene are on time, so nothing was written early. The clip only missed its last 4 s."""
    on_time = [_chunk(c.start_ts - 8, c.end_ts - 8, c.text) for c in AHEAD]
    assert _repair(monkeypatch, WRITTEN, on_time)[0] == _texts(WRITTEN)


def test_a_clip_with_a_part_of_the_scene_says_it(monkeypatch):
    """Five of its 16 words are enough: they were heard before the second copy."""
    assert _repair(monkeypatch, WRITTEN, HEARD + [_chunk(8.4, 10.0, "Where did you put the")])[0] == _texts(WRITTEN)


@pytest.mark.parametrize("heard", ["Thank you.", "What kind?", "[Music]", "♪", "Somebody sings of the sea and the long way home."])
def test_a_clip_that_misses_the_other_lines_is_no_witness(monkeypatch, heard):
    """A refrain sung twice, a line shouted twice: a clip that hears something else there can't take one away."""
    assert _repair(monkeypatch, WRITTEN, [_chunk(0.5, 2.0, heard)])[0] == _texts(WRITTEN)


#: Bubble Guppies S01E08 as large-v3-turbo wrote it on the CPU (12-22): the line is sung four times.
SUNG = [
    _chunk(0.0, 2.0, "Uh-huh."),
    _chunk(2.0, 4.0, "The x-ray."),
    _chunk(4.0, 7.0, "You're welcome."),
    _chunk(7.0, 9.0, "Excuse me, Doctor."),
    _chunk(9.0, 11.0, "What time is it?"),
    _chunk(11.0, 13.0, "It's time for lunch."),
    _chunk(13.0, 14.0, "It's time for lunch!"),
    _chunk(14.0, 15.0, "What time is it?"),
    _chunk(15.0, 16.0, "It's time for lunch!"),
    _chunk(16.0, 17.0, "What time is it?"),
    _chunk(17.0, 18.0, "It's time for lunch!"),
    _chunk(18.0, 19.0, "What time is it?"),
    _chunk(19.0, 20.0, "It's time for lunch!"),
    _chunk(20.0, 21.0, "It's lunch time!"),
]


@pytest.mark.parametrize(
    "heard",
    [
        [_chunk(0.0, 2.0, "What kind?")],  # a clip of the 2 s from 13 to 15 s, which took a line that is really sung
        [
            _chunk(0.0, 6.0, "You're welcome! Excuse me, Doctor."),
            _chunk(6.0, 10.0, "What time is it?"),
            _chunk(10.0, 12.0, "It's time for lunch!"),
        ],
    ],
)
def test_a_line_sung_four_times_stays_four_times(monkeypatch, heard):
    """Never loosen this: a real line lost is worse than an early copy that stays."""
    texts, _, clips, _ = _repair(monkeypatch, SUNG, heard)
    assert texts == _texts(SUNG)
    assert len(clips) == 1 and clips[0] >= twice.CLIP_MIN_SEC


def test_a_loop_is_left_to_its_own_re_decode(monkeypatch):
    """Cars, as large-v3-turbo wrote it on the CPU (12-22): a line that really comes once, and then twelve times more in a loop."""
    said = [
        _chunk(30.0, 31.0, "I think McQueen is out of the race!"),
        _chunk(31.0, 32.0, "McQueen's safe!"),
        _chunk(32.0, 33.0, "He's back on the track!"),
        _chunk(33.0, 37.0, "Float like a Cadillac, sting like a Beamer!"),
        _chunk(37.0, 38.0, "Gotcha!"),
        _chunk(38.0, 39.0, "Gotcha!"),
        _chunk(39.0, 43.0, "Lightning McQueen is gonna win the best!"),
    ]
    again = [_chunk(43.0 + n, 44.0 + n, "I think McQueen is out of the race!") for n in range(3)]
    again += [_chunk(46.0 + n, 47.0 + n, "McQueen is out of the race!") for n in range(11)]
    heard = [
        _chunk(0.0, 1.0, "I think McQueen is out of the race!"),
        _chunk(1.0, 3.0, "McQueen's safe! He's back on the track!"),
        _chunk(3.0, 7.0, "Float like a Cadillac? Sting like a Beamer!"),
        _chunk(7.0, 9.0, "Gotcha! Gotcha!"),
    ]
    texts, _, clips, _ = _repair(monkeypatch, said + again, heard)
    assert texts == _texts(said + again[:3], heard)  # the loop's clip, from where the eleven begin
    assert clips[1:] == [11.0]


def test_a_copy_with_nothing_before_it_stays(monkeypatch):
    """There is no other line to hear, so there's no telling whether the clip is right."""
    assert _repair(monkeypatch, FIRST + SECOND + AFTER, [_chunk(0.5, 2.0, "What kind?")])[0] == _texts(FIRST, SECOND, AFTER)


@pytest.mark.parametrize("heard", [RuntimeError("the device is gone"), ValueError("no audio"), []])
def test_a_clip_that_fails_or_has_no_text_changes_nothing(monkeypatch, heard):
    """An error or an empty clip says nothing about the sound."""
    assert _repair(monkeypatch, WRITTEN, heard)[0] == _texts(WRITTEN)


def test_a_cancelled_job_ends(monkeypatch):
    """Anything but a decode error goes up as it is."""
    with pytest.raises(KeyboardInterrupt):
        _repair(monkeypatch, WRITTEN, KeyboardInterrupt())


def test_three_copies_end_as_one(monkeypatch):
    """Two windows in a row ran ahead: one clip up to the last copy, which stays."""
    texts, _, clips, _ = _repair(monkeypatch, AHEAD + FIRST + _later(FIRST, 4) + _later(SECOND, 4), HEARD)
    assert texts == _texts(HEARD, SECOND)
    assert clips == [14.0]


def test_two_scenes_in_one_chunk_have_a_clip_each(monkeypatch):
    """The later one is put right first, so the earlier one's place stays right."""
    texts, _, clips, _ = _repair(monkeypatch, WRITTEN + _later(WRITTEN, 30), HEARD)
    assert texts == 2 * _texts(BEFORE, HEARD, SECOND, AFTER)
    assert clips == [10.0, 10.0]


def test_the_words_of_the_second_copy_stay(monkeypatch):
    """The decoder times the words of both copies where they are spoken, in the second one."""
    spoken = [SimpleNamespace(start_ts=t, end_ts=t + 0.2, word=" w") for t in (9.1, 12.2, 18.3, 20.6, 24.1)]
    result = _repair(monkeypatch, WRITTEN, HEARD, words=spoken)[3]
    assert [w.start_ts for w in result.words] == [18.3, 20.6, 24.1]  # the clip brings its own for the rest, none here


def test_the_clip_takes_in_lines_on_fine_times_for_its_length(monkeypatch):
    """Touching lines are enough for a copy, whole seconds aren't needed; a clip under 10 s mishears."""
    fine = [_chunk(14.0, 16.4, FIRST[0].text), _chunk(16.4, 18.0, FIRST[1].text)]
    lines = [_chunk(5.0, 7.9, "The night shift starts."), _chunk(9.3, 11.1, "Is he all right?"), _chunk(12.0, 13.7, "They took him up.")]
    assert _repair(monkeypatch, lines + fine + SECOND, HEARD)[2] == [13.0]


@pytest.mark.parametrize(
    "written",
    [
        AHEAD + [_chunk(14.0, 15.0, "Come on, come on!"), _chunk(15.0, 16.0, "Come on, come on!")],  # too few words
        [_chunk(float(t), t + 1.0, "I didn't do it.") for t in range(5)],  # a decoder loop
        AHEAD + FIRST + _later(SECOND, 2),  # a pause before the second copy
        AHEAD + FIRST + AFTER,  # said once
        AHEAD + FIRST + [_chunk(18.0, 22.0, "Nobody has seen them since the summer, and he swears he gave them back.")] + _later(SECOND, 4),
    ],
)
def test_other_repeats_are_not_decoded_again(monkeypatch, written):
    """Short shouts, loops, and repeats after a pause or after other lines cost no clip."""
    monkeypatch.setattr(config_intel, "INTEL_LOOP_REDECODE", False)
    assert _repair(monkeypatch, written, HEARD)[2] == []


def test_the_second_copy_may_be_cut_into_more_lines():
    """One long line first, then the same words in five."""
    parts = ["Where did you put", "the keys", "to the boat?", "Anna, we have to leave", "the house now."]
    second = [_chunk(18.0 + n, 19.0 + n, part) for n, part in enumerate(parts)]
    one = [_chunk(14.0, 18.0, " ".join(parts))]
    assert [found[:3] for found in twice.copies(AHEAD + one + second)] == [(0, 4, 3)]


def test_a_clip_is_at_most_one_window_long():
    """Whole seconds can go on for minutes; a window can't."""
    long = [_chunk(float(t), t + 1.0, f"Line number {t}.") for t in range(40)]
    assert [found[:3] for found in twice.copies(long + _later(FIRST, 26) + _later(SECOND, 26))] == [(14, 42, 40)]


def test_nothing_of_the_clip_starts_after_the_second_copy():
    """The decoder can write times past the clip's end; intel_beam drops what starts there and holds the ends."""
    heard = HEARD + [_chunk(9.6, 15.0, "And one more thing."), _chunk(10.4, 12.0, "Somebody else.")]
    pipeline = SimpleNamespace(generate=lambda _audio, _config: SimpleNamespace(chunks=heard, words=None, language="en"))
    audio, given = np.full(30 * RATE, 0.1, dtype=np.float32), SimpleNamespace(chunks=WRITTEN, words=None, language="en")
    chunks = twice.repair(SimpleNamespace(pipeline=pipeline), audio, SimpleNamespace(hotwords=None, language="<|en|>"), given).chunks
    assert [(c.start_ts, c.end_ts) for c in chunks[4:6]] == [(17.6, 18.0), (18.0, 20.5)]


@pytest.mark.parametrize("switch, language", [(False, "<|en|>"), (True, None)])
def test_off_or_before_the_language_is_fixed(monkeypatch, switch, language):
    """``INTEL_TWICE_REDECODE=false``, or an auto-detected first chunk: as it was."""
    monkeypatch.setattr(config_intel, "INTEL_TWICE_REDECODE", switch)
    texts, _, clips, _ = _repair(monkeypatch, WRITTEN, HEARD, language=language)
    assert (texts, clips) == (_texts(WRITTEN), [])


def test_a_clip_that_ends_open_doesnt_have_the_lines_after_it_decoded_again(monkeypatch):
    """The clip's last line can come back without an end (a loop). It ends where the next line begins, not with the chunk."""
    later = [_chunk(float(k), k + 1.0, f"Line number {k} of the talk.") for k in range(26, 60)]
    heard = [*HEARD[:2], _chunk(7.0, -1, "I can't say more.")]
    texts, _starts, clips, _result = _repair(monkeypatch, WRITTEN + later, heard, masked=True)
    assert clips == [10.0]
    assert texts == _texts(BEFORE, heard, SECOND, AFTER, later)
