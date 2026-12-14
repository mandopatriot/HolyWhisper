"""sung_rule: which segments are sung, and which sung runs are background songs."""

import numpy as np
import pytest

from modules.inference.pipeline import sung_rule

SPEECH, SONG = (0.6, 0.0), (0.005, 0.05)  # (Speech, Singing) of a spoken and of a sung segment
ALICE, BOB, SINGER = np.eye(4)[0], np.eye(4)[1], np.eye(4)[2]


def _seg(start, length=5.0):
    """A segment of ``length`` seconds starting at ``start``."""
    return {"start": start, "end": start + length, "text": "x"}


def _talk(voice, count=8, start=0.0):
    """``count`` spoken segments of 5 s in one voice: 40 s, a dialogue speaker."""
    return [(_seg(start + 6.0 * k), SPEECH, voice) for k in range(count)]


def _verdicts(rows, **limits):
    """The verdicts for rows of (segment, tags, voice), with any thresholds overridden."""
    segments, tags, voices = zip(*rows)
    return sung_rule.verdicts(list(segments), np.array(tags), np.array(voices, dtype=float), sung_rule.Thresholds(**limits))


def test_the_ratio_is_singing_against_speech():
    """log10 of (Singing + 0.001) over (Speech + 0.001)."""
    ratio = sung_rule.sung_ratio(np.array([SPEECH, SONG, (0.0, 0.0)]))
    assert ratio[0] == pytest.approx(np.log10(0.001 / 0.601))
    assert ratio[1] == pytest.approx(np.log10(0.051 / 0.006))
    assert ratio[2] == pytest.approx(0.0)


def test_speech_gets_no_verdict():
    """Spoken segments are None, whatever their voice."""
    assert _verdicts(_talk(ALICE)) == [None] * 8


def test_without_a_vocal_stem_a_sung_segment_is_only_sung():
    """No voices: sung is found, but nothing is judged."""
    assert sung_rule.verdicts([_seg(0.0), _seg(6.0)], np.array([SPEECH, SONG]), None) == [None, sung_rule.SUNG]


def test_a_song_in_a_speakers_voice_is_scene_singing():
    """The singer also speaks, so the song is kept."""
    rows = _talk(ALICE) + [(_seg(100.0), SONG, ALICE), (_seg(106.0), SONG, ALICE)]
    assert _verdicts(rows)[-2:] == [sung_rule.SCENE, sung_rule.SCENE]


def test_a_song_in_a_voice_nobody_speaks_with_is_background():
    """The singer never speaks, so the song is dropped."""
    rows = _talk(ALICE) + _talk(BOB, start=50.0) + [(_seg(200.0), SONG, SINGER), (_seg(206.0), SONG, SINGER)]
    assert _verdicts(rows)[-2:] == [sung_rule.BACKGROUND, sung_rule.BACKGROUND]


def test_the_runs_voice_is_the_mean_of_its_segments():
    """One segment alone would miss the speaker; the run as a whole matches."""
    mostly_alice = ALICE + 0.5 * SINGER
    off = SINGER + 0.3 * ALICE
    rows = _talk(ALICE) + [(_seg(100.0), SONG, mostly_alice), (_seg(106.0), SONG, mostly_alice), (_seg(112.0), SONG, off)]
    assert _verdicts(rows)[-3:] == [sung_rule.SCENE] * 3


def test_runs_more_than_the_gap_apart_are_judged_separately():
    """Each run gets its own verdict; a wider gap setting makes them one run."""
    rows = _talk(ALICE) + [(_seg(100.0), SONG, ALICE), (_seg(110.1, length=6.0), SONG, SINGER)]
    assert _verdicts(rows)[-2:] == [sung_rule.SCENE, sung_rule.BACKGROUND]
    assert _verdicts(rows, run_gap_sec=6.0)[-2:] == [sung_rule.SCENE, sung_rule.SCENE]  # one run: mean cosine 0.71


def test_someone_talking_over_a_background_song_is_an_ordinary_line():
    """Sung by the ratio, but with clear speech: kept, and not marked as sung."""
    shout = (0.2, 0.1)
    rows = _talk(ALICE) + [(_seg(100.0), SONG, SINGER), (_seg(106.0), shout, SINGER)]
    assert _verdicts(rows)[-2:] == [sung_rule.BACKGROUND, None]
    assert _verdicts(rows, keep_speech=1.0)[-2:] == [sung_rule.BACKGROUND, sung_rule.BACKGROUND]


def test_a_run_too_short_to_judge_is_kept_as_ordinary_lines():
    """Under 6 s of sung segments in a voice nobody speaks with: not dropped, and not marked as sung."""
    rows = _talk(ALICE) + [(_seg(100.0, length=2.0), SONG, SINGER), (_seg(103.0, length=3.9), SONG, SINGER)]
    assert _verdicts(rows)[-2:] == [None, None]
    assert _verdicts(rows, min_run_sec=5.9)[-2:] == [sung_rule.BACKGROUND, sung_rule.BACKGROUND]
    assert _verdicts(rows, min_run_sec=0.0)[-2:] == [sung_rule.BACKGROUND, sung_rule.BACKGROUND]


def test_a_runs_length_is_its_segments_added_up_not_its_span():
    """Two 2 s segments 4 s apart span 8 s and hold 4 s of singing; two of 3 s hold exactly 6."""
    short = _talk(ALICE) + [(_seg(100.0, length=2.0), SONG, SINGER), (_seg(106.0, length=2.0), SONG, SINGER)]
    assert _verdicts(short)[-2:] == [None, None]
    enough = _talk(ALICE) + [(_seg(100.0, length=3.0), SONG, SINGER), (_seg(104.0, length=3.0), SONG, SINGER)]
    assert _verdicts(enough)[-2:] == [sung_rule.BACKGROUND, sung_rule.BACKGROUND]


def test_a_short_run_in_a_speakers_voice_is_still_scene_singing():
    """The guard is against dropping; a match is a match at any length."""
    rows = _talk(ALICE) + [(_seg(100.0, length=1.0), SONG, ALICE)]
    assert _verdicts(rows)[-1] == sung_rule.SCENE


def test_with_no_dialogue_speaker_nothing_is_judged():
    """Under 30 s of clean speech in any one voice: sung stays sung, nothing is dropped."""
    rows = _talk(ALICE, count=5) + [(_seg(100.0), SONG, SINGER)]
    assert _verdicts(rows)[-1] == sung_rule.SUNG
    only_songs = [(_seg(0.0), SONG, SINGER), (_seg(6.0), SONG, SINGER)]
    assert _verdicts(only_songs) == [sung_rule.SUNG, sung_rule.SUNG]


def test_a_sung_segment_without_a_voice_stays_sung_and_is_left_out_of_its_run():
    """A NaN voice takes no part in the run and gets no verdict of its own."""
    silent = np.full(4, np.nan)
    rows = _talk(ALICE) + [(_seg(100.0, length=6.0), SONG, SINGER), (_seg(106.0), SONG, silent)]
    assert _verdicts(rows)[-2:] == [sung_rule.BACKGROUND, sung_rule.SUNG]


def test_speakers_come_only_from_confident_speech():
    """A singer's unmarked lines can't make the singer a speaker: clean speech needs both the ratio and the level."""
    murky = (0.3, 0.02)  # Speech 0.3 passes the level; ratio -1.16 is neither sung nor clean
    rows = _talk(ALICE) + [(_seg(100.0 + 6 * k), murky, SINGER) for k in range(8)] + [(_seg(200.0, length=6.0), SONG, SINGER)]
    assert _verdicts(rows)[-1] == sung_rule.BACKGROUND


def test_two_speakers_are_two_clusters_and_a_run_matches_either():
    """The best match over all dialogue speakers decides."""
    rows = _talk(ALICE) + _talk(BOB, start=50.0) + [(_seg(200.0), SONG, BOB)]
    assert _verdicts(rows)[-1] == sung_rule.SCENE


def test_one_clean_segment_long_enough_is_a_speaker():
    """A single 40 s segment is a cluster of one."""
    rows = [(_seg(0.0, length=40.0), SPEECH, ALICE), (_seg(100.0), SONG, ALICE), (_seg(200.0, length=6.0), SONG, SINGER)]
    assert _verdicts(rows)[1:] == [sung_rule.SCENE, sung_rule.BACKGROUND]


def test_the_thresholds_move_the_verdicts():
    """match and ratio are the settings the rule is tuned with."""
    half = ALICE + SINGER  # cosine 0.71 to Alice
    rows = _talk(ALICE) + [(_seg(100.0, length=6.0), SONG, half)]
    assert _verdicts(rows)[-1] == sung_rule.SCENE
    assert _verdicts(rows, match=0.8)[-1] == sung_rule.BACKGROUND
    assert _verdicts(rows, ratio=1.5)[-1] is None  # the song's ratio is 0.93


def _angle(degrees):
    """A unit vector at ``degrees``."""
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])


def test_clusters_use_the_average_link_not_the_nearest_member():
    """0 and 40 degrees join (0.23). 85 degrees is 0.29 from the nearer one but 0.60 from the pair."""
    vectors = np.stack([_angle(0), _angle(40), _angle(85)])
    labels = sung_rule._clusters(vectors, 0.4)
    assert labels[0] == labels[1] != labels[2]
    assert len(set(sung_rule._clusters(vectors, 0.65))) == 1


def test_clusters_of_one_vector_and_of_far_vectors():
    """One vector is one cluster; orthogonal vectors never join."""
    assert list(sung_rule._clusters(np.array([[1.0, 0.0]]), 0.7)) == [0]
    assert len(set(sung_rule._clusters(np.eye(5), 0.7))) == 5


def test_clusters_match_a_brute_force_average_link():
    """Against the plain definition: merge the closest pair of clusters until none is within the link."""
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(4, 6))[rng.integers(0, 4, 60)] + rng.normal(scale=0.8, size=(60, 6))
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    dist = 1.0 - unit @ unit.T
    groups = [[k] for k in range(len(vectors))]
    while len(groups) > 1:
        pairs = [(dist[np.ix_(a, b)].mean(), i, j) for i, a in enumerate(groups) for j, b in enumerate(groups) if i < j]
        best, i, j = min(pairs)
        if best > 0.7:
            break
        groups[i] += groups.pop(j)
    labels = sung_rule._clusters(vectors, 0.7)
    assert sorted(sorted(group) for group in groups) == sorted(sorted(np.flatnonzero(labels == label)) for label in set(labels))


def test_runs_follow_time_not_the_order_segments_arrive_in():
    """Two songs 100 s apart, listed out of order with dialogue between: still two runs, two verdicts."""
    rows = (
        [(_seg(300.0), SONG, SINGER)] + _talk(ALICE) + [(_seg(200.0), SONG, ALICE), (_seg(306.0), SONG, SINGER), (_seg(206.0), SONG, ALICE)]
    )
    verdicts = _verdicts(rows)
    assert [verdicts[0], verdicts[-3], verdicts[-2], verdicts[-1]] == [
        sung_rule.BACKGROUND,
        sung_rule.SCENE,
        sung_rule.BACKGROUND,
        sung_rule.SCENE,
    ]


def test_a_short_segment_inside_a_long_one_does_not_cut_the_run():
    """0-30 s, then 2-4 s inside it, then 32 s: one run, since the run has reached 30 s."""
    rows = _talk(ALICE, start=100.0) + [
        (_seg(0.0, length=30.0), SONG, SINGER),
        (_seg(2.0, length=2.0), SONG, SINGER),
        (_seg(32.0), SONG, ALICE * 9),
    ]
    assert sung_rule._runs([row[0] for row in rows], [8, 9, 10], 5.0) == [[8, 9, 10]]
    assert _verdicts(rows)[-3:] == [sung_rule.SCENE] * 3  # judged together: the mean voice is mostly Alice's
