"""sung_rule: in a short sung run, a line that hears more Speech than Singing loses its music notes."""

import numpy as np

from modules.inference.pipeline import sung_rule

SPEECH, SONG = (0.6, 0.0), (0.005, 0.05)
SHOUT = (0.3, 0.06)  # Singing/Speech -0.69: sung by the rule's -0.75, but more Speech than Singing
ALICE = np.eye(4)[0]


def _seg(start, length=4.0):
    """A segment of ``length`` seconds starting at ``start``."""
    return {"start": start, "end": start + length, "text": "x"}


def _verdicts(rows, **limits):
    """The verdicts for rows of (segment, tags, voice), with any thresholds overridden."""
    segments, tags, voices = zip(*rows)
    return sung_rule.verdicts(list(segments), np.array(tags), np.array(voices, dtype=float), sung_rule.Thresholds(**limits))


def _talk(count=8):
    """40 s of Alice speaking: a dialogue speaker the rule can match."""
    return [(_seg(6.0 * k, 5.0), SPEECH, ALICE) for k in range(count)]


def test_a_lone_shout_over_music_is_an_ordinary_line():
    """One shout in a speaker's voice: scene singing before, an ordinary line now."""
    rows = _talk() + [(_seg(100.0), SHOUT, ALICE)]
    assert _verdicts(rows, mark_short_run_sec=0.0)[-1] == sung_rule.SCENE
    assert _verdicts(rows)[-1] is None


def test_a_long_run_keeps_its_notes_even_on_speech_heavy_lines():
    """Shout-like lines inside a run of 10 s or more of sung time keep their notes: that's a song."""
    rows = _talk() + [(_seg(100.0 + 4.5 * k), SHOUT, ALICE) for k in range(3)]
    assert _verdicts(rows)[-3:] == [sung_rule.SCENE] * 3


def test_a_short_run_of_real_singing_keeps_its_notes():
    """A short run whose lines hear more Singing than Speech is still marked."""
    rows = _talk() + [(_seg(100.0), SONG, ALICE)]
    assert _verdicts(rows)[-1] == sung_rule.SCENE


def test_without_voices_a_short_speech_heavy_line_is_unmarked_too():
    """No vocal stem: lines are only SUNG, and the same short-run bar applies."""
    verdicts = sung_rule.verdicts([_seg(0.0), _seg(50.0)], np.array([SHOUT, SONG]), None)
    assert verdicts == [None, sung_rule.SUNG]


def test_dropped_background_lines_are_left_alone():
    """The bar only takes notes off; what the rule drops as background stays dropped."""
    singer, murmur = np.eye(4)[2], (0.12, 0.05)  # more Speech than Singing, but under keep_speech
    rows = _talk() + [(_seg(200.0), murmur, singer), (_seg(204.5), murmur, singer)]
    assert _verdicts(rows, min_run_sec=0.0)[-2:] == [sung_rule.BACKGROUND, sung_rule.BACKGROUND]
