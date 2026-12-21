"""INTEL_VAD_MODE=compact: the speech regions joined, decoded, and mapped back (intel_compact)."""

import importlib
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.inference.engines import intel_compact
from modules.inference.engines.base import SegmentWrapper

# Two regions with a long gap: 1-3 s and 10-12 s. Joined with a 0.5 s gap: 0-2 s and 2.5-4.5 s.
TABLE = intel_compact.offset_table([{"start": 1.0, "end": 3.0}, {"start": 10.0, "end": 12.0}])


def _word(start, end, text=" w"):
    return SimpleNamespace(start=start, end=end, word=text, probability=1.0)


class TestOffsets:
    """The table and the time mapping."""

    def test_table_records_compact_and_original_starts(self):
        """Each region gets its place on the joined timeline and its original start."""
        assert TABLE == [(0.0, 1.0, 2.0), (2.5, 10.0, 2.0)]

    @pytest.mark.parametrize(("t", "expected"), [(0.0, 1.0), (1.5, 2.5), (3.0, 10.5), (4.5, 12.0)])
    def test_times_inside_regions_map_to_the_original(self, t, expected):
        """A time inside a region keeps its offset from the region start."""
        assert intel_compact.to_original(t, TABLE) == expected

    @pytest.mark.parametrize("t", [2.0, 2.2, 2.5])
    def test_a_start_in_the_gap_belongs_to_the_next_region(self, t):
        """A start at a region's end (the gap's first instant), inside the silence, or at the next start opens the next region."""
        assert intel_compact.to_original(t, TABLE) == 10.0

    @pytest.mark.parametrize("t", [2.2, 2.5])
    def test_an_end_in_the_gap_or_at_the_next_start_closes_the_previous_region(self, t):
        """An end never lands in the removed silence or jumps to the next region."""
        assert intel_compact.to_original(t, TABLE, is_end=True) == 3.0

    def test_a_first_region_not_at_zero_and_times_past_the_end_are_clamped(self):
        """Times outside the joined audio clamp to the region bounds."""
        table = intel_compact.offset_table([{"start": 5.0, "end": 6.0}])
        assert intel_compact.to_original(-1.0, table) == 5.0
        assert intel_compact.to_original(9.0, table) == 6.0


class TestSegments:
    """Segments and words on the original timeline."""

    def test_segment_and_words_inside_one_region(self):
        """Everything shifts by the region's offset."""
        seg = SegmentWrapper(start=2.7, end=3.5, text=" Hi", words=[_word(2.7, 3.1), _word(3.1, 3.5)])
        out = intel_compact.map_segment(seg, TABLE)
        assert (out.start, out.end) == (10.2, 11.0)
        assert [(w.start, w.end) for w in out.words] == [(10.2, 10.6), (10.6, 11.0)]

    def test_the_756_case_a_word_started_in_the_gap_lands_in_the_next_region(self):
        """S01E05: "I remember" placed in the silence before a region came out 59 s early; now it opens the region."""
        seg = SegmentWrapper(start=2.3, end=3.4, text=" I remember", words=[_word(2.3, 2.6), _word(2.7, 3.4)])
        out = intel_compact.map_segment(seg, TABLE)
        assert out.start == 10.0
        assert [w.start for w in out.words] == [10.0, 10.2]

    def test_a_segment_starting_in_a_region_tail_and_running_on_opens_the_next_region(self):
        """S01E05 "Professor Davis": a start 0.4 s before the region's end on a span that crosses the join."""
        out = intel_compact.map_segment(SegmentWrapper(start=1.6, end=3.5, text=" Professor Davis"), TABLE)
        assert (out.start, out.end) == (10.0, 11.0)

    def test_a_segment_ending_inside_its_region_keeps_a_tail_start(self):
        """Real speech in a region's last half second stays there when it ends there."""
        out = intel_compact.map_segment(SegmentWrapper(start=1.6, end=1.95, text=" Yes"), TABLE)
        assert (out.start, out.end) == (2.6, 2.95)

    def test_a_segment_starting_earlier_in_the_region_keeps_its_start(self):
        """A span starting well inside the region and crossing the join is left as faster-whisper maps it."""
        out = intel_compact.map_segment(SegmentWrapper(start=1.0, end=3.5, text=" Long line"), TABLE)
        assert out.start == 2.0

    def test_the_hey_case_a_word_at_a_region_tail_moves_and_keeps_its_length(self):
        """Probe "Hey,": placed in the last 20 ms of a region, running into the gap; it opens the next region."""
        seg = SegmentWrapper(start=1.98, end=3.2, text=" Hey, you", words=[_word(1.98, 2.04), _word(2.6, 3.0)])
        out = intel_compact.map_segment(seg, TABLE)
        assert [(w.start, w.end) for w in out.words] == [(10.0, 10.06), (10.1, 10.5)]
        assert out.start == 10.0

    def test_a_tail_segment_ending_in_the_gap_keeps_a_positive_length(self):
        """Moved from a tail with its end in the gap, it keeps its decoded length in the new region."""
        out = intel_compact.map_segment(SegmentWrapper(start=1.7, end=2.3, text=" Hm"), TABLE)
        assert (out.start, out.end) == (10.0, 10.6)

    def test_a_tail_word_ending_in_the_next_region_keeps_its_decoded_end(self):
        """Its end is the decoder's own time in the new region; only the tail and the gap are dropped."""
        seg = SegmentWrapper(start=1.8, end=2.8, text=" word", words=[_word(1.8, 2.8)])
        out = intel_compact.map_segment(seg, TABLE)
        assert (out.words[0].start, out.words[0].end) == (10.0, 10.3)

    def test_a_word_wholly_in_the_gap_collapses_at_the_next_region(self):
        """A gap-only word is not given a length it never had in audio."""
        seg = SegmentWrapper(start=2.1, end=2.4, text=" uh", words=[_word(2.1, 2.4)])
        out = intel_compact.map_segment(seg, TABLE)
        assert (out.words[0].start, out.words[0].end) == (10.0, 10.0)

    def test_a_word_never_stretches_across_a_gap(self):
        """A word starting in one region ends with that region, not 7 s later in the next."""
        seg = SegmentWrapper(start=1.0, end=3.0, text=" long", words=[_word(1.0, 3.0)])
        out = intel_compact.map_segment(seg, TABLE)
        assert (out.words[0].start, out.words[0].end) == (2.0, 3.0)

    def test_a_segment_spanning_a_join_ends_at_its_last_word(self):
        """Its words sit in the first region, so the cue does not hang across the 7 s gap."""
        seg = SegmentWrapper(start=1.0, end=2.9, text=" Hello", words=[_word(1.0, 1.8)])
        out = intel_compact.map_segment(seg, TABLE)
        assert (out.start, out.end) == (2.0, 2.8)

    def test_a_segment_whose_words_are_past_a_join_starts_at_its_first_word(self):
        """10 Cloverfield Lane: the segment opened in one region and every word was spoken in the next."""
        seg = SegmentWrapper(start=1.0, end=3.5, text=" this is it", words=[_word(2.6, 2.9), _word(3.0, 3.4)])
        out = intel_compact.map_segment(seg, TABLE)
        assert (out.start, out.end) == (10.1, 10.9)

    def test_a_one_word_segment_past_a_join_starts_at_the_word(self):
        """One word is enough to know where the speech is; the segment never ends before it starts."""
        seg = SegmentWrapper(start=0.5, end=3.0, text=" Hey", words=[_word(2.8, 3.0)])
        out = intel_compact.map_segment(seg, TABLE)
        assert (out.start, out.end) == (10.3, 10.5)

    def test_a_decoded_end_short_of_the_moved_start_ends_at_the_last_word(self):
        """The decoder's end fell before its own words past the join: the segment ends with them, never at zero length."""
        seg = SegmentWrapper(start=1.0, end=1.5, text=" late", words=[_word(2.6, 3.0)])
        out = intel_compact.map_segment(seg, TABLE)
        assert (out.start, out.end) == (10.1, 10.5)

    def test_words_in_the_start_region_leave_the_start_alone(self):
        """A first word in the same region as the start: the decoder's start stays."""
        seg = SegmentWrapper(start=0.5, end=3.4, text=" Hi there", words=[_word(1.0, 1.4), _word(2.6, 3.4)])
        out = intel_compact.map_segment(seg, TABLE)
        assert out.start == 1.5

    def test_a_segment_spanning_a_join_without_words_covers_the_gap(self):
        """Without words there is nothing better than mapping both ends, as faster-whisper does."""
        out = intel_compact.map_segment(SegmentWrapper(start=1.0, end=3.0, text=" x"), TABLE)
        assert (out.start, out.end) == (2.0, 10.5)
        assert out.words is None

    def test_namespace_segments_keep_their_shape(self):
        """A plain segment without a words field does not grow one."""
        out = intel_compact.map_segment(SimpleNamespace(start=0.5, end=1.0, text=" a"), TABLE)
        assert (out.start, out.end) == (1.5, 2.0)
        assert "words" not in vars(out)

    def test_closing_the_mapped_stream_closes_the_decoder(self):
        """Stopping early must stop the decode underneath."""
        source = mock.MagicMock()
        source.__iter__.return_value = iter([SegmentWrapper(start=0.1, end=0.2, text=" a")])
        mapped = intel_compact.iter_mapped(source, TABLE)
        next(mapped)
        mapped.close()
        source.close.assert_called_once()


class TestSplits:
    """Chunk boundaries on the joined timeline."""

    def test_short_audio_is_one_chunk(self):
        """Under the chunk length there is nothing to cut."""
        assert intel_compact.join_split_points(TABLE, 4.0, 300.0) == [0.0, 4.0]

    def test_cuts_land_on_joins_near_the_target(self):
        """With regions every 50 s, cuts fall in the middle of the gap before a region."""
        regions = [{"start": i * 60.0, "end": i * 60.0 + 50.0} for i in range(20)]
        table = intel_compact.offset_table(regions)
        points = intel_compact.join_split_points(table, 1000.0, 300.0)
        gaps = {start - 0.25 for start, _, _ in table[1:]}
        assert points[0] == 0.0 and points[-1] == 1000.0
        assert all(p in gaps for p in points[1:-1])
        assert points[1] == pytest.approx(302.75)

    def test_one_long_region_is_cut_at_the_target(self):
        """A single region with no join nearby is cut at the target, as the masked timeline does."""
        table = intel_compact.offset_table([{"start": 0.0, "end": 700.0}])
        assert intel_compact.join_split_points(table, 700.0, 300.0) == [0.0, 300.0, 600.0, 700.0]


class TestPlan:
    """Which audio is decoded."""

    def _plan(self, mode, vad_filter=True, padded=None):
        audio = np.arange(16000 * 14, dtype=np.float32)
        regions = [{"start": 1.0, "end": 3.0}, {"start": 10.0, "end": 12.0}] if padded is None else padded
        split = mock.Mock(return_value=[0.0, 14.0])
        mask = mock.Mock(return_value="masked")
        with mock.patch("modules.core.config_intel.INTEL_VAD_MODE", mode):
            return intel_compact.plan(audio, regions, vad_filter=vad_filter, chunk_sec=300.0, split=split, mask=mask), audio, split, mask

    def test_mask_mode_is_the_old_path(self):
        """The default decodes the masked full timeline with the engine's own split points."""
        plan, _, split, mask = self._plan("mask")
        assert plan.audio == "masked" and plan.split_points == [0.0, 14.0] and plan.table == []
        mask.assert_called_once()
        split.assert_called_once()

    def test_compact_mode_joins_the_regions(self):
        """Only the two regions' samples are decoded, with 0.5 s of silence between them."""
        plan, audio, split, mask = self._plan("compact")
        expected = np.concatenate([audio[16000:48000], np.zeros(8000, dtype=np.float32), audio[160000:192000]])
        assert np.array_equal(plan.audio, expected)
        assert plan.split_points == [0.0, 4.5]
        mask.assert_not_called()
        split.assert_not_called()

    @pytest.mark.parametrize(("vad_filter", "padded"), [(False, None), (True, [])])
    def test_without_vad_or_regions_the_audio_is_untouched(self, vad_filter, padded):
        """No VAD, or VAD that found nothing usable: the full audio, as before, in either mode."""
        plan, audio, _, mask = self._plan("compact", vad_filter=vad_filter, padded=padded)
        assert plan.audio is audio
        mask.assert_not_called()
        assert plan.masked is False

    @pytest.mark.parametrize("mode", ["mask", "compact"])
    def test_a_masked_or_compacted_plan_says_so(self, mode):
        """The skipped-stretch re-decode reads this, not whether segment timing runs (INTEL_SEGMENT_TIMING)."""
        assert self._plan(mode)[0].masked is True


@pytest.fixture(name="engine")
def fixture_engine(monkeypatch):
    """An engine on mocked OpenVINO; the decoder returns one segment at 2.7-3.5 s of what it hears."""
    monkeypatch.setitem(sys.modules, "openvino_genai", mock.MagicMock())
    module = importlib.reload(importlib.import_module("modules.inference.engines.intel_engine"))
    engine = module.IntelWhisperEngine("/path/to/model", "CPU")
    chunk = SimpleNamespace(start_ts=2.7, end_ts=3.5, text=" Hello")
    engine.pipeline.generate.return_value = SimpleNamespace(chunks=[chunk], language="en")
    return engine


def test_engine_decodes_the_joined_regions_and_returns_original_times(engine):
    """In compact mode the model hears 4 s of speech plus the 0.5 s join; the segment lands at 10.2 s."""
    detector = mock.Mock(return_value=[{"start": 1.5, "end": 2.5}, {"start": 10.5, "end": 11.5}])
    with (
        mock.patch("modules.core.config_intel.INTEL_VAD_MODE", "compact"),
        mock.patch("modules.core.config_intel_timing.INTEL_SEGMENT_TIMING", True),
        mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", detector),
        mock.patch("modules.core.config_intel.INTEL_WINDOW_PAD_SEC", 1.0),
    ):
        audio = np.ones(16000 * 14, dtype=np.float32)
        segments, _ = engine.transcribe(audio, language="en", vad_filter=True, speech_pad_ms=500)
        (segment,) = list(segments)
    heard = engine.pipeline.generate.call_args[0][0]
    # The 4.5 s of joined speech and gap, then INTEL_WINDOW_PAD_SEC (1 s) of zeros (intel_window_pad).
    joined = 16000 * 4 + 8000
    assert len(heard) == joined + 16000
    assert not heard[joined:].any()
    assert segment.start == pytest.approx(10.2)
    assert segment.end == pytest.approx(11.0)
    assert segment.text == " Hello"


@pytest.mark.parametrize("gap", [0.0, 2.0])
def test_the_gap_follows_the_setting(gap):
    """INTEL_COMPACT_GAP_SEC sets the silence between regions; 0 joins them back to back."""
    regions = [{"start": 1.0, "end": 3.0}, {"start": 10.0, "end": 12.0}]
    audio = np.ones(16000 * 14, dtype=np.float32)
    with (
        mock.patch("modules.core.config_intel.INTEL_COMPACT_GAP_SEC", gap),
        mock.patch("modules.core.config_intel.INTEL_VAD_MODE", "compact"),
    ):
        table = intel_compact.offset_table(regions)
        plan = intel_compact.plan(audio, regions, vad_filter=True, chunk_sec=300.0, split=mock.Mock(), mask=mock.Mock())
    assert table == [(0.0, 1.0, 2.0), (2.0 + gap, 10.0, 2.0)]
    assert len(plan.audio) == int(16000 * (4.0 + gap))
    assert intel_compact.to_original(2.0 + gap + 0.5, table) == 10.5


class TestSpeechEnds:
    """Where joined regions end on the decoded timeline, for the word-time correction."""

    def test_a_masked_plan_has_none(self):
        assert intel_compact.Plan(np.zeros(16000, dtype=np.float32), [0.0, 1.0]).speech_ends() == []

    def test_each_joined_region_ends_after_its_length(self):
        table = [(0.0, 5.0, 2.0), (2.5, 9.0, 1.5)]
        assert intel_compact.Plan(np.zeros(16000, dtype=np.float32), [0.0, 4.0], table).speech_ends() == [2.0, 4.0]


def test_chunk_word_ends_are_region_ends_inside_the_chunk_then_its_length():
    """Region ends before or at the chunk's start, or at or past its end, are left out."""
    ends = intel_compact.chunk_word_ends([10.0, 312.5, 340.0, 650.0], 300.0, 300.0)
    assert ends == (12.5, 40.0, 300.0)


def test_chunk_word_ends_on_a_masked_timeline_are_the_chunk_length():
    assert intel_compact.chunk_word_ends([], 0.0, 30.0) == (30.0,)


def test_chunk_words_carry_the_mask_whatever_the_segment_timing():
    """With INTEL_SEGMENT_TIMING off (timing_corrects False) a masked chunk is still masked."""
    plan = intel_compact.Plan(np.zeros(16000, dtype=np.float32), [0.0, 1.0], masked=True)
    assert intel_compact.chunk_words(plan, 0.0, 1.0, False).masked is True
    assert intel_compact.chunk_words(None, 0.0, 1.0, True).masked is False


def test_chunk_words_without_a_plan_end_at_the_chunk():
    context = intel_compact.chunk_words(None, 0.0, 30.0, True)
    assert context.ends == (30.0,)
    assert context.file_time(12.5) == 12.5
    assert context.timing_corrects is True


def test_chunk_words_on_the_compact_timeline_map_times_back_to_the_file():
    table = [(0.0, 5.0, 2.0), (2.5, 9.0, 1.5)]
    plan = intel_compact.Plan(np.zeros(16000, dtype=np.float32), [0.0, 4.0], table)
    context = intel_compact.chunk_words(plan, 0.0, 4.0, False)
    assert context.ends == (2.0, 4.0)
    assert context.file_time(3.0) == 9.5
    assert context.timing_corrects is False
