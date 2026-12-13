"""Sung lines in the subtitle writers and the default layout: music notes around a cue flagged ``sung``."""

import importlib
import os
from pathlib import Path
from unittest import mock

import pytest

from modules.core import config_sung, subtitle_layout, subtitles

NOTE = "♪"
_LYRIC = "Life could be a dream if I could take you up in paradise up above if you would tell me I'm the only one"


@pytest.fixture(autouse=True)
def _defaults():
    with (
        mock.patch.object(config_sung, "SUNG_LINES_MARKS", True),
        mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False),
        mock.patch.multiple(
            "modules.core.config_subtitles",
            SUBTITLE_DEFAULT_LAYOUT=True,
            SUBTITLE_MAX_LINE_WIDTH=42,
            SUBTITLE_MAX_LINES=2,
            SUBTITLE_MIN_DURATION=1.0,
            SUBTITLE_MAX_CPS=20.0,
            SUBTITLE_MAX_DURATION=5.0,
            SUBTITLE_MIN_GAP=0.084,
        ),
    ):
        yield


def _result(*segments):
    """A result holding ``segments``."""
    return {"segments": list(segments)}


def _texts(srt):
    """The text of each SRT block."""
    return ["\n".join(block.split("\n")[2:]) for block in srt.strip().split("\n\n")]


def test_every_writer_puts_notes_around_a_sung_line_only():
    """SRT, VTT, TXT and TSV mark the sung line and leave the spoken one."""
    result = _result({"start": 0.0, "end": 2.0, "text": " Sh-boom ", "sung": True}, {"start": 3.0, "end": 4.0, "text": "Low and slow."})
    assert _texts(subtitles.generate_srt(result)) == [f"{NOTE} Sh-boom {NOTE}", "Low and slow."]
    assert f"{NOTE} Sh-boom {NOTE}\n" in subtitles.generate_vtt(result)
    assert subtitles.generate_txt(result) == f"{NOTE} Sh-boom {NOTE}\nLow and slow."
    assert subtitles.generate_tsv(result).split("\n")[1:] == [f"0\t2000\t{NOTE} Sh-boom {NOTE}", "3000\t4000\tLow and slow."]


def test_the_segment_itself_keeps_its_plain_text():
    """The writers never change the segment, so JSON stays plain."""
    segment = {"start": 0.0, "end": 2.0, "text": "Sh-boom", "sung": True}
    subtitles.generate_srt(_result(segment), default_layout=True)
    assert segment == {"start": 0.0, "end": 2.0, "text": "Sh-boom", "sung": True}


def test_marks_off_writes_a_sung_line_like_any_other():
    """SUNG_LINES_MARKS=false."""
    result = _result({"start": 0.0, "end": 2.0, "text": "Sh-boom", "sung": True})
    with mock.patch.object(config_sung, "SUNG_LINES_MARKS", False):
        assert _texts(subtitles.generate_srt(result)) == ["Sh-boom"]
        assert subtitles.generate_txt(result) == "Sh-boom"


def test_the_notes_go_inside_the_speaker_prefix():
    """The speaker label stays first."""
    result = _result({"start": 0.0, "end": 2.0, "text": "Sh-boom", "sung": True, "speaker": "SPEAKER_00"})
    assert _texts(subtitles.generate_srt(result)) == [f"[SPEAKER_00]: {NOTE} Sh-boom {NOTE}"]


def test_a_request_width_wraps_the_notes_with_the_text():
    """A caller's max_line_width wraps the marked text."""
    result = _result({"start": 0.0, "end": 4.0, "text": "Life could be a dream sweetheart", "sung": True})
    assert _texts(subtitles.generate_srt(result, max_line_width=20)) == [f"{NOTE} Life could be a\ndream sweetheart {NOTE}"]


def test_karaoke_vtt_text_is_marked_too():
    """The highlighted rendering sits between the notes as well."""
    words = [{"word": "Sh-boom", "start": 0.0, "end": 1.0}]
    vtt = subtitles.generate_vtt(_result({"start": 0.0, "end": 1.0, "text": "Sh-boom", "sung": True, "words": words}), highlight_words=True)
    cue = vtt.strip().rsplit("\n", maxsplit=1)[-1]
    assert cue.startswith(f"{NOTE} ") and cue.endswith(f" {NOTE}")


def test_every_cue_split_from_a_sung_segment_is_marked_and_fits_the_width():
    """Each cue has its own pair of notes, within 42 characters a line, and no word is lost."""
    srt = subtitles.generate_srt(_result({"start": 10.0, "end": 22.0, "text": _LYRIC, "sung": True}), default_layout=True)
    cues = _texts(srt)
    assert len(cues) > 1
    assert all(cue.startswith(f"{NOTE} ") and cue.endswith(f" {NOTE}") for cue in cues)
    assert all(len(line) <= 42 for cue in cues for line in cue.split("\n"))
    assert " ".join(cue.replace("\n", " ").strip(f"{NOTE} ") for cue in cues) == _LYRIC


def test_the_width_is_reserved_only_when_the_notes_are_written():
    """Four characters, for a sung cue with marks on."""
    cue = {"text": "x", "sung": True}
    assert subtitle_layout._width_for(cue, 42) == 38
    assert subtitle_layout._width_for({"text": "x"}, 42) == 42
    with mock.patch.object(config_sung, "SUNG_LINES_MARKS", False):
        assert subtitle_layout._width_for(cue, 42) == 42


def test_a_sung_line_and_a_spoken_line_are_never_joined():
    """Squeezed together, two spoken lines share a cue; a sung and a spoken one keep their own."""
    sung_then_spoken = [{"start": 0.0, "end": 0.5, "text": "Whoo!", "sung": True}, {"start": 0.6, "end": 2.0, "text": "What up?"}]
    assert len(subtitle_layout.lay_out(sung_then_spoken, max_line_width=42, max_lines=2)) == 2
    spoken_then_sung = [
        {"start": 0.0, "end": 0.5, "text": "Hey.", "sung": False},
        {"start": 0.6, "end": 2.0, "text": "La la", "sung": True},
    ]
    assert len(subtitle_layout.lay_out(spoken_then_sung, max_line_width=42, max_lines=2)) == 2


def test_two_squeezed_sung_lines_share_a_cue_with_one_pair_of_notes():
    """Joined as two lines: a note opens the first and closes the second."""
    segments = [{"start": 0.0, "end": 0.5, "text": "Sh-boom", "sung": True}, {"start": 0.6, "end": 2.0, "text": "Sh-boom", "sung": True}]
    assert _texts(subtitles.generate_srt(_result(*segments), default_layout=True)) == [f"{NOTE} Sh-boom\nSh-boom {NOTE}"]


def test_a_sung_flag_that_is_false_or_missing_is_the_same_voice():
    """sung=False joins with a segment that has no flag."""
    segments = [{"start": 0.0, "end": 0.5, "text": "Hey.", "sung": False}, {"start": 0.6, "end": 2.0, "text": "What up?"}]
    assert len(subtitle_layout.lay_out(segments, max_line_width=42, max_lines=2)) == 1


@pytest.mark.parametrize(("raw", "expected"), [(None, True), ("", False), ("true", True), ("1", True), ("false", False), ("no", False)])
def test_the_marks_setting_parses(raw, expected):
    """Unset is on; only true, 1 and yes turn it on."""
    env = {key: value for key, value in os.environ.items() if key != "SUNG_LINES_MARKS"}
    if raw is not None:
        env["SUNG_LINES_MARKS"] = raw
    try:
        with mock.patch.dict(os.environ, env, clear=True):
            assert importlib.reload(config_sung).SUNG_LINES_MARKS is expected
    finally:
        importlib.reload(config_sung)


def test_compose_forwards_the_marks_setting():
    """docker-compose.yml forwards SUNG_LINES_MARKS with the code's default."""
    text = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    assert "- SUNG_LINES_MARKS=${SUNG_LINES_MARKS:-true}" in text


def test_a_cue_cut_to_the_line_count_still_closes_with_a_note():
    """max_line_count drops the overflow; the closing note goes on the last line that is kept."""
    result = _result({"start": 0.0, "end": 4.0, "text": "Life could be a dream if I could take you up in paradise up above", "sung": True})
    (cue,) = _texts(subtitles.generate_srt(result, max_line_width=20, max_line_count=2))
    lines = cue.split("\n")
    assert len(lines) == 2 and lines[0].startswith(f"{NOTE} ") and lines[1].endswith(f" {NOTE}")
    assert all(len(line) <= 20 for line in lines)
    assert f"{NOTE}" not in cue[2:-2]
    vtt = subtitles.generate_vtt(result, max_line_width=20, max_line_count=2)
    assert vtt.rstrip().endswith(f" {NOTE}")


def test_highlighted_srt_blocks_are_marked_too():
    """Word highlighting writes one block per word; each puts the notes after the speaker prefix, like the other writers."""
    words = [{"word": "Sh-boom", "start": 0.0, "end": 1.0}, {"word": "sh-boom", "start": 1.0, "end": 2.0}]
    segment = {"start": 0.0, "end": 2.0, "text": "Sh-boom sh-boom", "sung": True, "words": words, "speaker": "SPEAKER_00"}
    cues = _texts(subtitles.generate_srt(_result(segment), highlight_words=True))
    assert len(cues) == 2
    assert all(cue.startswith(f"[SPEAKER_00]: {NOTE} ") and cue.endswith(f" {NOTE}") for cue in cues)
    plain = _texts(subtitles.generate_srt(_result({**segment, "sung": False}), highlight_words=True))
    assert [cue.replace(f"{NOTE} ", "").replace(f" {NOTE}", "") for cue in cues] == plain
    unnamed = _texts(subtitles.generate_srt(_result({**segment, "speaker": None}), highlight_words=True))
    assert all(cue.startswith(f"{NOTE} ") and cue.endswith(f" {NOTE}") for cue in unnamed)


def test_a_sung_cue_and_a_spoken_cue_with_the_same_words_are_both_kept():
    """Stacked repeats are dropped only when they are the same kind of line."""
    stacked = [{"start": 10.0, "end": 11.0, "text": "Hey now", "sung": True}, {"start": 10.05, "end": 11.5, "text": "Hey now"}]
    assert len(subtitle_layout.lay_out(stacked, max_line_width=42, max_lines=1)) == 2
    repeats = [
        {"start": 10.0, "end": 11.0, "text": "Hey now", "sung": True},
        {"start": 10.05, "end": 11.5, "text": "Hey now", "sung": True},
    ]
    assert len(subtitle_layout.lay_out(repeats, max_line_width=42, max_lines=1)) == 1
