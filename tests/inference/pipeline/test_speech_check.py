"""Post-decode speech check: stock phrases with no speech under them are dropped."""

from unittest import mock

import pytest

from modules.inference.pipeline import speech_check

_SPEECH = [{"start": 10.0, "end": 12.0}, {"start": 30.0, "end": 31.0}]


def _seg(start, end, text):
    return {"start": start, "end": end, "text": text}


@pytest.fixture(autouse=True)
def _defaults():
    with mock.patch.multiple("modules.core.config_speech_check", SPEECH_CHECK=True, SPEECH_CHECK_PAD_SEC=0.3):
        yield


def _run(segments, regions=None):
    regions = _SPEECH if regions is None else regions
    with mock.patch.object(speech_check.vad, "get_speech_timestamps_from_path", return_value=regions) as vad_call:
        return speech_check.drop_unspoken_stock_phrases(segments, "/tmp/a.wav"), vad_call


def test_stock_phrase_over_silence_is_dropped_and_real_lines_stay():
    segments = [_seg(10.2, 11.8, "Where is he?"), _seg(20.0, 22.0, "Thank you."), _seg(25.42, 26.04, "you")]
    kept, _ = _run(segments)
    assert [seg["text"] for seg in kept] == ["Where is he?"]


def test_stock_phrase_with_speech_under_it_stays():
    kept, _ = _run([_seg(11.0, 11.5, "Thank you."), _seg(31.2, 31.6, "Okay.")])
    assert [seg["text"] for seg in kept] == ["Thank you.", "Okay."]


def test_speech_within_the_pad_counts():
    kept, _ = _run([_seg(12.25, 13.0, "you")])
    assert len(kept) == 1
    kept, _ = _run([_seg(12.35, 13.0, "you")])
    assert not kept


def test_a_line_that_only_contains_a_stock_phrase_is_not_one():
    """Only a whole-segment match counts: real dialogue containing "thank you" stays."""
    kept, _ = _run([_seg(20.0, 22.0, "Thank you for the ride, Mack.")])
    assert len(kept) == 1


@pytest.mark.parametrize("text", ["I'm sorry.", "I'm sorry", "  YOU  ", "Thanks for watching!", "Thank you."])
def test_phrase_match_ignores_case_and_punctuation(text):
    assert speech_check.is_stock_phrase({"text": text})


def test_hyphens_split_words_and_apostrophes_join_them():
    assert speech_check.is_stock_phrase({"text": "Bye-bye."})
    assert speech_check.is_stock_phrase({"text": "I\u2019m sorry."})
    assert not speech_check.is_stock_phrase({"text": "I am sorry, Mack."})


def test_no_stock_phrase_means_no_vad_pass():
    kept, vad_call = _run([_seg(0.0, 1.0, "Hello there.")])
    assert len(kept) == 1
    vad_call.assert_not_called()


def test_no_regions_keeps_everything():
    """An empty VAD result may be a failure, so nothing is dropped on it."""
    segments = [_seg(20.0, 22.0, "Thank you.")]
    kept, _ = _run(segments, regions=[])
    assert kept == segments


def test_an_outro_needs_speech_under_it():
    """Said, it stays; over silence, or when the VAD finds no speech at all, it goes."""
    said, invented = _seg(11.0, 12.0, "See you in the next life, brother."), _seg(20.0, 22.0, "Please subscribe to my channel!")
    assert _run([said, invented])[0] == [said]
    longer = _seg(24.0, 26.0, "Bye bye. I think he's going to be okay.")
    assert _run([longer, invented], regions=[])[0] == [longer]


def test_switch_off_keeps_everything():
    segments = [_seg(20.0, 22.0, "Thank you.")]
    with mock.patch("modules.core.config_speech_check.SPEECH_CHECK", False):
        kept, vad_call = _run(segments)
    assert kept == segments
    vad_call.assert_not_called()


def test_vad_runs_unpadded_at_the_transcription_threshold():
    with mock.patch("modules.core.config.VAD_THRESHOLD", 0.42):
        _, vad_call = _run([_seg(20.0, 22.0, "you")])
    vad_call.assert_called_once_with("/tmp/a.wav", 0.42, min_silence_duration_ms=500, speech_pad_ms=0)
