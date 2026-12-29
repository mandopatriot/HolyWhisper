"""gap_recheck: candidates, the pre-screen, packing, the acceptance tests and the merge, with a fake engine."""

import json
import wave
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.core import config_gap_recheck
from modules.inference.engines import worker_channel
from modules.inference.runtime import gap_recheck, gap_recheck_accept, gap_recheck_pack, model_segment_processing, run_decoding

RATE = gap_recheck_pack.RATE


def _seg(start, end, text="Some words here."):
    return {"start": start, "end": end, "text": text}


@pytest.fixture(name="on")
def _on(monkeypatch):
    """The re-check on, the tagger off, the defaults otherwise."""
    monkeypatch.setattr(config_gap_recheck, "GAP_RECHECK", True)
    monkeypatch.setattr(config_gap_recheck, "GAP_RECHECK_MIN_SPEECH_TAG", 0.0)
    monkeypatch.setattr(config_gap_recheck, "GAP_RECHECK_DUMP", "")


class TestCandidates:
    """Gaps between, before and after the segments."""

    def test_gaps_of_the_minimum_or_more_with_their_neighbours(self):
        """0.5 s or more: before the first, between, and after the last; shorter ones are skipped."""
        gaps = gap_recheck.candidates([_seg(1.0, 2.0, "One."), _seg(2.3, 4.0, "Two."), _seg(6.0, 7.0, "Three.")], 9.0)
        assert [(g["start"], g["end"]) for g in gaps] == [(0.0, 1.0), (4.0, 6.0), (7.0, 9.0)]
        assert (gaps[1]["before"], gaps[1]["after"]) == ("Two.", "Three.")

    def test_an_overlapped_segment_does_not_open_a_false_gap(self):
        """A segment inside a longer one: the gap starts at the longer one's end."""
        gaps = gap_recheck.candidates([_seg(0.0, 5.0, "Long."), _seg(1.0, 2.0, "Inside."), _seg(6.0, 7.0)], 7.0)
        assert [(g["start"], g["end"], g["before"]) for g in gaps] == [(5.0, 6.0, "Long.")]


class TestPack:
    """Clips of up to 30 s, joined by half a second of silence, mapped back by midpoint."""

    def test_gaps_join_into_clips_up_to_the_limit(self):
        """With a 0.25 s pad, three 10 s gaps fit two to a clip (10.5 + 0.5 + 10.5) and the third starts a new one."""
        clips = gap_recheck_pack.plan([(10, 20), (40, 50), (70, 80)], 0.25, 100.0)
        assert [len(c) for c in clips] == [2, 1]
        assert clips[0][1].at == pytest.approx(11.0) and clips[0][1].start == pytest.approx(39.75)

    def test_a_gap_longer_than_a_clip_is_split(self):
        """A 70 s gap is three clips of a third each, all for the same candidate."""
        clips = gap_recheck_pack.plan([(0, 70)], 0.0, 100.0)
        assert [p.index for c in clips for p in c] == [0, 0, 0] and all(c[0].length <= 30 for c in clips)

    def test_segments_map_back_by_midpoint_and_the_join_drops_out(self):
        """A segment in the second piece moves to that gap's file time; one in the join's silence is dropped."""
        clip = gap_recheck_pack.plan([(10, 12), (40, 42)], 0.0, 100.0)[0]
        index, moved = gap_recheck_pack.to_file_time({"start": 2.6, "end": 3.4, "text": "x", "words": [{"start": 2.6, "end": 3.0}]}, clip)
        assert index == 1 and (moved["start"], moved["end"]) == (40.1, 40.9) and moved["words"][0]["start"] == 40.1
        assert gap_recheck_pack.to_file_time({"start": 2.1, "end": 2.4, "text": "x"}, clip) is None

    def test_a_word_from_another_piece_is_left_out(self):
        """A segment mapped to the first piece keeps only the words whose own midpoint is in it."""
        clip = gap_recheck_pack.plan([(10, 12), (40, 42)], 0.0, 100.0)[0]
        words = [{"start": 1.0, "end": 1.4, "word": "a"}, {"start": 2.6, "end": 3.0, "word": "b"}]
        _, moved = gap_recheck_pack.to_file_time({"start": 0.5, "end": 2.2, "text": "a b", "words": words}, clip)
        assert [w["word"] for w in moved["words"]] == ["a"]

    def test_samples_place_each_piece_and_write_a_wav(self, tmp_path):
        """Each piece's audio at its place, silence between; a 16 kHz mono 16-bit file."""
        audio = np.arange(100 * RATE, dtype=np.float32) / (100 * RATE)
        clip = gap_recheck_pack.plan([(10, 11), (20, 21)], 0.0, 100.0)[0]
        out = gap_recheck_pack.samples(clip, audio)
        join_start, join_end = RATE, int(1.5 * RATE)
        assert len(out) == int(2.5 * RATE) and out[0] == audio[10 * RATE] and not out[join_start:join_end].any()
        assert out[join_end] == audio[20 * RATE] and out[-1] == audio[21 * RATE - 1]
        gap_recheck_pack.write_wav(str(tmp_path / "c.wav"), out)
        with wave.open(str(tmp_path / "c.wav")) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (RATE, 1, 2, len(out))


class TestAccept:
    """Each engine-neutral test, one at a time."""

    GAP = (10.0, 12.0)

    @pytest.mark.parametrize(
        ("segments", "neighbours", "verdict"),
        [
            ([_seg(10.2, 11.8, "Where did you put the keys?")], ("Hello.", "Over there."), "kept"),
            ([_seg(10.2, 11.8, "  ")], ("", ""), "no text"),
            ([_seg(8.5, 10.4, "Where did you put the keys?")], ("", ""), "outside the gap"),
            ([_seg(10.2, 11.8, "go go go go go go go go go go go go go go go go go go")], ("", ""), "loop"),
            ([_seg(10.2, 11.8, "Thank you.")], ("", ""), "stock phrase"),
            ([_seg(10.2, 11.0, "You."), _seg(11.0, 11.8, "You.")], ("", ""), "stock phrase"),
            ([_seg(10.2, 11.8, "Where did you put the keys?")], ("Where did you put the keys?", ""), "echo"),
            ([_seg(10.2, 11.8, "In the style of a news broadcast.")], ("", "", "In the style of a news broadcast."), "echo"),
            ([_seg(10.2, 11.8, "One two three four five six seven eight nine ten eleven twelve thirteen")], ("", ""), "words per second"),
        ],
    )
    def test_verdicts(self, segments, neighbours, verdict):
        """Kept, or the first test failed."""
        assert gap_recheck_accept.verdict(segments, self.GAP, neighbours) == verdict


def test_the_word_rate_is_judged_on_the_text_as_it_will_be_clipped():
    """Twelve words over 2 s, 0.7 s of it outside the gap: 6 words/s before clipping, over 9 after, so it isn't kept."""
    segment = _seg(9.0, 11.0, "one two three four five six seven eight nine ten eleven twelve")
    assert gap_recheck_accept.verdict([segment], (9.7, 14.0), ("", "")) == "words per second"


def test_a_stock_phrase_someone_says_is_kept():
    """ "Thank you." with Silero speech under it is a line, as speech_check rules."""
    assert gap_recheck_accept.verdict([_seg(10.2, 11.8, "Thank you.")], (10.0, 12.0), ("", ""), [(10.0, 11.9)]) == "kept"


def test_kept_segments_are_clipped_to_their_gap():
    """Context-pad time is cut off a kept segment and its words, so it never overlaps the lines around the gap."""
    out = gap_recheck_pack.clipped([{"start": 9.8, "end": 11.0, "text": "x", "words": [{"start": 9.8, "end": 10.3}]}], (10.0, 12.0))
    assert (out[0]["start"], out[0]["end"], out[0]["words"][0]["start"]) == (10.0, 11.0, 10.0)


class FakeModel:
    """Returns one segment per call at clip time 0.2-1.6 s with the given text; records the calls."""

    def __init__(self, text="Where did you put the keys?"):
        self.text = text
        self.calls = []

    def transcribe(self, path, **kwargs):
        """Decode nothing; hand back one segment."""
        self.calls.append((path, kwargs))
        return [_seg(0.2, 1.6, self.text)], SimpleNamespace(language="en")


@pytest.fixture(name="pipeline")
def _pipeline(monkeypatch):
    """60 s of audio, Silero finding speech at 20.2-21.8 s, segment processing passed through."""
    monkeypatch.setattr(gap_recheck.vad, "decode_audio", lambda path: np.zeros(60 * RATE, dtype=np.float32))
    monkeypatch.setattr(gap_recheck.vad, "get_speech_timestamps", lambda audio, **kw: [{"start": 20.2, "end": 21.8}])
    monkeypatch.setattr(gap_recheck.model_segment_processing, "segment_dicts", lambda segments: [dict(s) for s in segments])


CONSUME = {"task": "transcribe"}
FIRST_PASS = [_seg(0.0, 20.0, "Before."), _seg(22.0, 60.0, "After.")]


def test_off_changes_nothing_and_decodes_nothing(monkeypatch, pipeline):
    """GAP_RECHECK unset: the segments come back as they were."""
    monkeypatch.setattr(config_gap_recheck, "GAP_RECHECK", False)
    model = FakeModel()
    assert gap_recheck.apply(model, "/a.wav", list(FIRST_PASS), None, options={}, consume=CONSUME) == FIRST_PASS and not model.calls


def test_a_voiced_gap_is_decoded_and_its_text_kept(on, pipeline, tmp_path, monkeypatch):
    """The 20-22 s gap has speech: one packed clip, the text lands in file time, and the clip file is removed."""
    monkeypatch.setattr(gap_recheck.config, "get_temp_dir", lambda: str(tmp_path))
    model = FakeModel()
    out = gap_recheck.apply(model, "/a.wav", list(FIRST_PASS), None, options={"language": "en"}, consume=CONSUME)
    assert [s["text"] for s in out] == ["Before.", "Where did you put the keys?", "After."]
    assert (out[1]["start"], out[1]["end"]) == (20.0, 21.35)
    assert model.calls[0][1]["vad_filter"] is False and model.calls[0][1]["language"] == "en"
    assert not list(tmp_path.iterdir())


def test_a_card_that_hangs_is_waited_for_once(on, pipeline, tmp_path, monkeypatch):
    """Each wait can take half an hour, and the film is already done."""
    monkeypatch.setattr(gap_recheck.config, "get_temp_dir", lambda: str(tmp_path))
    one_each = [[(at, at + 2.0)] for at in (3.0, 13.0, 23.0)]
    monkeypatch.setattr(gap_recheck.gap_recheck_pack, "plan", lambda *_args: one_each)
    monkeypatch.setattr(gap_recheck.gap_recheck_pack, "samples", lambda _clip, audio: audio[:RATE])
    model = mock.Mock()
    model.transcribe.side_effect = worker_channel.WorkerTimeoutError("no answer within 1800s")
    assert gap_recheck.apply(model, "/a.wav", list(FIRST_PASS), None, options={"language": "en"}, consume=CONSUME) == FIRST_PASS
    assert model.transcribe.call_count == 1
    assert not list(tmp_path.iterdir())


def test_an_echo_of_the_neighbour_is_not_kept(on, pipeline):
    """The decoder repeating the next line: decoded, judged an echo, left out."""
    out = gap_recheck.apply(FakeModel("After."), "/a.wav", list(FIRST_PASS), None, options={}, consume=CONSUME)
    assert [s["text"] for s in out] == ["Before.", "After."]


def test_a_gap_without_speech_is_never_decoded(on, pipeline, monkeypatch):
    """Silero hears nothing in the gap: no decode at all."""
    monkeypatch.setattr(gap_recheck.vad, "get_speech_timestamps", lambda audio, **kw: [])
    model = FakeModel()
    gap_recheck.apply(model, "/a.wav", list(FIRST_PASS), None, options={}, consume=CONSUME)
    assert not model.calls


def test_a_sung_gap_is_skipped_by_the_tagger(on, pipeline, monkeypatch):
    """The tagger on: Singing well above Speech, so the gap isn't decoded."""
    monkeypatch.setattr(config_gap_recheck, "GAP_RECHECK_MIN_SPEECH_TAG", 0.1)
    monkeypatch.setattr(gap_recheck.sung_models, "tagger_weights", lambda: {})
    monkeypatch.setattr(gap_recheck.sound_tagger, "tags", lambda audio, weights: np.array([[0.2, 0.9], [0.2, 0.9]]))
    model = FakeModel()
    gap_recheck.apply(model, "/a.wav", list(FIRST_PASS), None, options={}, consume=CONSUME)
    assert not model.calls


def test_the_first_pass_task_and_prompt_are_used(on, pipeline):
    """The clips are decoded as the first pass was: its task and prompt reach the engine."""
    model = FakeModel()
    gap_recheck.apply(
        model, "/a.wav", list(FIRST_PASS), None, options={"language": "fr", "task": "translate", "initial_prompt": "Hi."}, consume=CONSUME
    )
    assert {k: model.calls[0][1][k] for k in ("language", "task", "initial_prompt")} == {
        "language": "fr",
        "task": "translate",
        "initial_prompt": "Hi.",
    }


def test_a_tagger_that_fails_to_run_leaves_silero_to_decide(on, pipeline, monkeypatch):
    """The tagger on, but its inference raises: the gap is decoded on Silero's word."""
    monkeypatch.setattr(config_gap_recheck, "GAP_RECHECK_MIN_SPEECH_TAG", 0.1)
    monkeypatch.setattr(gap_recheck.sung_models, "tagger_weights", lambda: {})

    def broken(audio, weights):
        """Inference fails."""
        raise RuntimeError("tagger broke")

    monkeypatch.setattr(gap_recheck.sound_tagger, "tags", broken)
    model = FakeModel()
    gap_recheck.apply(model, "/a.wav", list(FIRST_PASS), None, options={}, consume=CONSUME)
    assert len(model.calls) == 1


def test_the_dump_gets_features_and_text(on, pipeline, tmp_path, monkeypatch):
    """MEASUREMENT ONLY: one JSON line per decoded gap, with its verdict and text."""
    dump = tmp_path / "dump.jsonl"
    monkeypatch.setattr(config_gap_recheck, "GAP_RECHECK_DUMP", str(dump))
    gap_recheck.apply(FakeModel(), "/x/a.wav", list(FIRST_PASS), None, options={}, consume=CONSUME)
    row = json.loads(dump.read_text(encoding="utf-8").splitlines()[0])
    assert (row["file"], row["verdict"], row["speech_sec"], row["segments"][0]["text"]) == (
        "a.wav",
        "kept",
        1.6,
        "Where did you put the keys?",
    )


def test_a_file_decoded_per_language_is_not_rechecked(monkeypatch):
    """Two language runs: the gaps would need each run's language and task, so the re-check is left out."""
    monkeypatch.setattr(run_decoding, "_one_call_per_language", lambda *a, **k: ([_seg(0, 1)], SimpleNamespace(language="en")))
    monkeypatch.setattr(run_decoding, "_grouped", lambda runs, clips: [("en", []), ("fr", [])])
    monkeypatch.setattr(run_decoding.gap_recheck, "apply", lambda *a, **k: pytest.fail("re-check called"))
    results, _, _ = run_decoding.decode(None, "/a.wav", [], options={}, consume={})
    assert len(results) == 1


def test_run_decoding_hands_its_result_to_the_recheck(monkeypatch):
    """The hook: run_decoding.decode returns what gap_recheck.apply made of its segments."""
    monkeypatch.setattr(run_decoding.resumable_decode, "decode", lambda *a, **k: ([_seg(0, 1)], SimpleNamespace(language="en")))
    monkeypatch.setattr(run_decoding.gap_recheck, "apply", lambda model, path, segs, info, **kw: segs + [_seg(2, 3, "Added.")])
    results, _, _ = run_decoding.decode(None, "/a.wav", [], options={}, consume={})
    assert [s["text"] for s in results] == ["Some words here.", "Added."]


def test_internal_segments_report_no_progress(monkeypatch):
    """The packed clips' segments become dicts without touching the request's live text or progress."""
    reported = []
    monkeypatch.setattr(model_segment_processing.scheduler, "update_task_metadata", lambda **kw: reported.append(kw))
    monkeypatch.setattr(model_segment_processing.scheduler, "update_task_progress", lambda *a, **kw: reported.append(a))
    out = model_segment_processing.segment_dicts([SimpleNamespace(start=1.0, end=2.0, text=" Hi. ", words=None)])
    assert out == [{"start": 1.0, "end": 2.0, "text": "Hi."}] and not reported


def test_an_empty_or_reversed_span_makes_no_piece():
    """A span clamped to nothing (or reversed) is skipped, not turned into a zero-length piece."""
    assert not gap_recheck_pack._parts(5.0, 5.0)
    assert not gap_recheck_pack._parts(6.0, 5.0)
    assert not gap_recheck_pack.plan([(120.0, 121.0)], 0.0, 100.0)
