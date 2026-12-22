"""Word-level timestamps on INTEL-WHISPER: segment rules, timeline, engine wiring, lead marker.

Split from test_intel_words.py to keep each module within the 600-line limit; the helpers
are repeated here so each file reads on its own.
"""

import importlib
import json
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.core import config_intel, whisper_family
from modules.inference.engines import intel_words
from modules.inference.engines.intel_words import IntelWord
from modules.inference.runtime import model_segment_processing


def _seg(start, end, text="x"):
    """A segment as _parse_response builds it."""
    return SimpleNamespace(start=start, end=end, text=text)


def _ov_word(start, end, word):
    """A WhisperWordTiming as the binding exposes it."""
    return SimpleNamespace(start_ts=start, end_ts=end, word=word, token_ids=[1])


def _only(segments):
    """The single SegmentWrapper a one-segment chunk produces."""
    produced = list(segments)
    assert len(produced) == 1
    return produced[0]


def _word(start, end, word=" w"):
    """A word as intel_words produces it."""
    return IntelWord(start=start, end=end, word=word)


@pytest.fixture(name="model_dir")
def fixture_model_dir(tmp_path):
    """A model directory whose generation_config.json the test writes."""

    def write(payload):
        """Write ``payload`` as the model's generation_config.json and return the directory."""
        (tmp_path / "generation_config.json").write_text(json.dumps(payload), encoding="utf-8")
        return str(tmp_path)

    return write


@pytest.fixture(autouse=True)
def reset_warning(monkeypatch):
    """Let each test see the once-only warning afresh."""
    monkeypatch.setattr(intel_words, "_WARNED_UNAVAILABLE", [])


class TestWhisperWordRules:
    """faster-whisper's adjustments after DTW, which OpenVINO GenAI leaves out."""

    def test_a_first_word_stretched_over_a_pause_is_cut_back(self):
        """The Cars probe: "Okay," started at the 30 s segment start and ran 8.5 s to the speech."""
        segments = [_seg(0.0, 0.62, " you"), _seg(30.0, 40.1, " Okay, here we go.")]
        buckets = [
            [_word(0.0, 0.2, " you")],
            [_word(30.0, 38.54, " Okay,"), _word(38.76, 39.58, " here"), _word(39.58, 39.76, " we"), _word(39.76, 39.94, " go.")],
        ]
        intel_words.apply_whisper_word_rules(segments, buckets)
        okay, here = buckets[1][0], buckets[1][1]
        # Median word 0.2 s, so 0.4 s at most. "here" was stretched too, so the two split
        # at here.end - 0.4, and "Okay," keeps 0.4 s before that. Parakeet: 38.40 to 39.12.
        assert okay.end == here.start == pytest.approx(39.18)
        assert okay.start == pytest.approx(38.78)

    def test_a_stretched_second_word_shares_the_cut(self):
        """When the second word is also too long, the two split at the boundary faster-whisper picks."""
        segments = [_seg(0.0, 0.3, " a"), _seg(5.0, 9.0, " b c d")]
        buckets = [
            [_word(0.0, 0.2, " a")],
            [_word(5.0, 5.2, " b"), _word(5.2, 8.0, " c"), _word(8.0, 8.2, " d")],
        ]
        intel_words.apply_whisper_word_rules(segments, buckets)
        first, second = buckets[1][0], buckets[1][1]
        assert first.end == second.start == pytest.approx(8.0 - 0.4)
        assert first.start == pytest.approx(8.0 - 0.8)

    def test_words_without_a_pause_are_left_alone(self):
        """Speech straight after speech is not a pause, however long the word."""
        segments = [_seg(0.0, 1.0, " a"), _seg(1.0, 2.0, " b")]
        buckets = [[_word(0.0, 0.9, " a")], [_word(0.9, 1.9, " b")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        assert (buckets[1][0].start, buckets[1][0].end) == (0.9, 1.9)

    def test_the_segment_wins_over_a_first_word_that_starts_well_before_it(self):
        """More than half a second early, the first word moves to the segment start or one median word before its end."""
        segments = [_seg(10.0, 12.0, " a b")]
        buckets = [[_word(9.0, 10.5, " a"), _word(10.5, 11.0, " b")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        # Median capped at 0.7 s: the pause rule leaves 10.5 - 1.4 = 9.1, then min(10.5 - 0.7, 10.0).
        assert buckets[0][0].start == pytest.approx(9.8)

    def test_the_segment_wins_over_a_last_word_that_ends_well_after_it(self):
        """More than half a second late, the last word ends at the segment end or one median word after its start."""
        segments = [_seg(0.0, 2.0, " a b")]
        buckets = [[_word(0.0, 0.5, " a"), _word(1.5, 3.0, " b")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        # max(1.5 + 0.7, 2.0)
        assert buckets[0][1].end == pytest.approx(2.2)

    def test_an_unclosed_segment_never_cuts_its_last_word(self):
        """OpenVINO's end -1.0 means open, not "ends before it started"."""
        segments = [_seg(0.0, -1.0, " a")]
        buckets = [[_word(0.0, 3.0, " a")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        assert buckets[0][0].end == 3.0

    def test_no_words_or_only_instant_words(self):
        """Nothing to measure, nothing changed."""
        buckets = [[_word(1.0, 1.0, " a")], []]
        intel_words.apply_whisper_word_rules([_seg(0.0, 2.0, " a"), _seg(2.0, 3.0, "")], buckets)
        assert (buckets[0][0].start, buckets[0][0].end) == (1.0, 1.0)

    def test_segment_times_are_never_changed(self):
        """A word request returns the same segments as a plain one."""
        segments = [_seg(0.0, 0.3, " a"), _seg(30.0, 40.0, " b c")]
        buckets = [[_word(0.0, 0.2, " a")], [_word(30.0, 38.0, " b"), _word(38.0, 38.2, " c")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        assert [(s.start, s.end) for s in segments] == [(0.0, 0.3), (30.0, 40.0)]


class TestOnTimeline:
    """Intel word timings: on timeline."""

    def test_segments_and_words_move_by_the_chunk_offset(self):
        """Segments and words move by the chunk offset."""
        segments = [_seg(0.0, 2.0, " Hi there.")]
        words = [_word(0.1, 0.4, " Hi"), _word(0.5, 0.9, " there.")]
        out = _only(intel_words.on_timeline(segments, words, 300.0))
        assert (out.start, out.end, out.text) == (300.0, 302.0, " Hi there.")
        assert [(w.start, w.end, w.word) for w in out.words] == [(300.1, 300.4, " Hi"), (300.5, 300.9, " there.")]

    def test_a_segment_without_words_carries_none(self):
        """A segment without words carries none."""
        out = _only(intel_words.on_timeline([_seg(1.0, 2.0)], [], 10.0))
        assert out.words is None
        assert "words" not in model_segment_processing._build_segment_dict(out)

    def test_a_segment_left_open_ends_at_its_last_word(self):
        """OpenVINO's end -1.0 went on as a time, and the segment came out with no length."""
        context = intel_words.ChunkWords(ends=(12.0, 40.0))
        out = _only(intel_words.on_timeline([_seg(5.0, -1.0, " Hi")], [_word(5.2, 5.6, " Hi")], 300.0, context))
        assert (out.start, out.end) == (305.0, 305.6)

    @pytest.mark.parametrize(("next_start", "end"), [(30.0, 312.0), (7.0, 307.0)])
    def test_an_open_segment_without_words_ends_with_its_audio_or_at_the_next_one(self, next_start, end):
        """It ends where the joined region it starts in does, or where the next segment starts if that's sooner."""
        segments = [_seg(5.0, -1.0, " Hi"), _seg(next_start, 35.0, " there")]
        out, _ = intel_words.on_timeline(segments, [], 300.0, intel_words.ChunkWords(ends=(12.0, 40.0)))
        assert (out.start, out.end) == (305.0, end)

    def test_the_api_shape_comes_out_of_segment_processing(self):
        """The api shape comes out of segment processing."""
        out = _only(intel_words.on_timeline([_seg(0.0, 1.0, " Hi")], [_word(0.2, 0.6, " Hi")], 5.0))
        seg = model_segment_processing._build_segment_dict(out)
        assert seg["words"] == [{"start": 5.2, "end": 5.6, "word": " Hi", "probability": 1.0}]


class TestIntelEngineWiring:
    """The engine end to end, with OpenVINO GenAI mocked."""

    @pytest.fixture(name="engine_module")
    def fixture_engine_module(self, monkeypatch):
        """intel_engine reloaded against a mocked openvino_genai."""
        genai = mock.MagicMock()
        monkeypatch.setitem(sys.modules, "openvino_genai", genai)
        module = importlib.reload(importlib.import_module("modules.inference.engines.intel_engine"))
        return module, genai

    def test_the_pipeline_is_built_for_words_when_enabled(self, monkeypatch, model_dir, engine_module):
        """The pipeline is built for words when enabled."""
        module, genai = engine_module
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", True)
        path = model_dir({"alignment_heads": [[1, 2]]})
        module.IntelWhisperEngine(path, device="GPU")
        genai.WhisperPipeline.assert_called_once_with(path, "GPU", word_timestamps=True)

    def test_transcribe_returns_words_on_the_file_timeline(self, monkeypatch, engine_module):
        """Transcribe returns words on the file timeline."""
        module = engine_module[0]
        monkeypatch.setattr(module.config, "INTEL_ASR_CHUNK_DURATION", 300)
        engine = module.IntelWhisperEngine("/m", device="GPU")
        gen_config = SimpleNamespace(word_timestamps=True, lang_to_id={"<|en|>": 1}, task_to_id={"transcribe": 1})
        engine.pipeline = mock.MagicMock()
        engine.pipeline.get_generation_config.return_value = gen_config
        engine.pipeline.generate.return_value = SimpleNamespace(
            chunks=[SimpleNamespace(start_ts=0.0, end_ts=1.0, text=" Hey there.")],
            words=[_ov_word(0.1, 0.4, " Hey"), _ov_word(0.5, 0.8, " there.")],
            language="<|en|>",
        )
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        with mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", return_value=[]):
            segments, _ = engine.transcribe(np.zeros(16000, dtype=np.float32), language="en", word_timestamps=True)
            (seg,) = list(segments)
        assert gen_config.word_timestamps is True
        assert [w.word for w in seg.words] == [" Hey", " there."]
        assert [t for w in seg.words for t in (w.start, w.end)] == pytest.approx([0.27, 0.57, 0.67, 0.97])
        assert (seg.start, seg.end, seg.text) == (0.0, 1.0, " Hey there.")

    def test_a_plain_request_on_a_word_pipeline_skips_the_dtw_pass(self, engine_module):
        """A plain request on a word pipeline skips the dtw pass."""
        module = engine_module[0]
        engine = module.IntelWhisperEngine("/m", device="GPU")
        gen_config = SimpleNamespace(word_timestamps=True, lang_to_id={}, task_to_id={})
        engine.pipeline.get_generation_config.return_value = gen_config
        engine.prepare_gen_config("en", "transcribe")
        assert gen_config.word_timestamps is False

    def test_language_detection_never_runs_the_dtw_pass(self, engine_module):
        """Language detection never runs the dtw pass."""
        module = engine_module[0]
        engine = module.IntelWhisperEngine("/m", device="GPU")
        gen_config = SimpleNamespace(word_timestamps=True)
        engine.pipeline.get_generation_config.return_value = gen_config
        engine.pipeline.generate.return_value = SimpleNamespace(language="fr")
        assert engine.detect_language(np.zeros(16000, dtype=np.float32))[0] == "fr"
        assert gen_config.word_timestamps is False


class TestLeadMarker:
    """word_lead_corrected_sec: the configured maximum lead correction (words near an audio boundary may move by less)."""

    def test_an_intel_answer_with_words_reports_the_lead_applied(self, monkeypatch):
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        segments = [{"start": 0.0, "end": 1.0, "text": "a", "words": [{"start": 0.2, "end": 0.5, "word": " a"}]}]
        assert intel_words.lead_marker("INTEL-WHISPER", segments) == {"word_lead_corrected_sec": 0.17}

    def test_the_correction_switched_off_reports_zero(self, monkeypatch):
        """0 tells the client nothing was added, so it still corrects."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.0)
        segments = [{"start": 0.0, "end": 1.0, "text": "a", "words": [{"start": 0.2, "end": 0.5, "word": " a"}]}]
        assert intel_words.lead_marker("INTEL-WHISPER", segments) == {"word_lead_corrected_sec": 0.0}

    def test_an_answer_without_words_has_no_marker(self):
        segments = [{"start": 0.0, "end": 1.0, "text": "a"}, {"start": 1.0, "end": 2.0, "text": "b", "words": []}]
        assert not intel_words.lead_marker("INTEL-WHISPER", segments)

    def test_another_engines_words_have_no_marker(self):
        """Only INTEL words were corrected; a faster-whisper answer says nothing."""
        segments = [{"start": 0.0, "end": 1.0, "text": "a", "words": [{"start": 0.2, "end": 0.5, "word": " a"}]}]
        assert not intel_words.lead_marker("FASTER-WHISPER", segments)


class TestLeadPerModel:
    """Turbo's DTW leads by about 0.08 s, large-v3's by 0.17 s (config_intel); a set INTEL_WORD_LEAD_SEC applies to both."""

    @pytest.mark.parametrize(
        ("model", "lead"),
        [
            ("/app/model_cache/whisper-openvino-turbo", 0.08),
            ("OpenVINO/whisper-large-v3-turbo-fp16-ov", 0.08),
            ("/app/model_cache/whisper-openvino", 0.17),
            ("OpenVINO/whisper-large-v3-fp16-ov", 0.17),
            ("", 0.17),
        ],
    )
    def test_unset_each_model_gets_its_own(self, monkeypatch, model, lead):
        """Unset, turbo gets 0.08 s and everything else large-v3's 0.17 s."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SET", False)
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        assert intel_words.lead_for(model) == lead

    def test_a_turbo_directory_is_judged_by_its_layers(self, monkeypatch, tmp_path):
        """A directory without "turbo" in its name is still turbo when its config.json says 4 decoder layers."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SET", False)
        model = tmp_path / "model"  # a neutral name: pytest's own directory name can contain "turbo"
        model.mkdir()
        (model / "config.json").write_text('{"encoder_layers": 32, "decoder_layers": 4}', encoding="utf-8")
        assert intel_words.lead_for(str(model)) == config_intel.INTEL_WORD_LEAD_TURBO_SEC
        (model / "config.json").write_text('{"encoder_layers": 32, "decoder_layers": 32}', encoding="utf-8")
        whisper_family.is_turbo.cache_clear()
        assert intel_words.lead_for(str(model)) == config_intel.INTEL_WORD_LEAD_SEC

    @pytest.mark.parametrize("value", [0.0, 0.12])
    def test_a_set_value_applies_to_every_model(self, monkeypatch, value):
        """A set INTEL_WORD_LEAD_SEC, 0 included, overrides both models' own leads."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SET", True)
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", value)
        assert intel_words.lead_for("/m/whisper-openvino-turbo") == value
        assert intel_words.lead_for("/m/whisper-openvino") == value

    def test_the_words_move_by_the_lead_given(self, monkeypatch):
        """Words move by the lead passed in; with none, by INTEL_WORD_LEAD_SEC."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        result = SimpleNamespace(words=[_ov_word(1.0, 1.4, " hi"), _ov_word(1.5, 2.0, " there")])
        moved = intel_words.words_from_result(result, lead=0.08)
        assert [(round(w.start, 3), round(w.end, 3)) for w in moved] == [(1.08, 1.48), (1.58, 2.08)]
        assert [round(w.start, 3) for w in intel_words.words_from_result(result)] == [1.17, 1.67]

    @pytest.mark.parametrize(("model", "lead"), [("/m/whisper-openvino-turbo", 0.08), ("/m/whisper-openvino", 0.17)])
    def test_the_engine_moves_its_words_by_its_models_lead(self, monkeypatch, model, lead):
        """IntelWhisperEngine takes its lead from its model path and applies it to the words it returns."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SET", False)
        monkeypatch.setitem(sys.modules, "openvino_genai", mock.MagicMock())
        module = importlib.reload(importlib.import_module("modules.inference.engines.intel_engine"))
        monkeypatch.setattr(module.config, "INTEL_ASR_CHUNK_DURATION", 300)
        engine = module.IntelWhisperEngine(model, device="GPU")
        assert (engine.word_lead, engine.model_id) == (lead, model)
        engine.pipeline = mock.MagicMock()
        engine.pipeline.get_generation_config.return_value = SimpleNamespace(
            word_timestamps=True, lang_to_id={"<|en|>": 1}, task_to_id={"transcribe": 1}
        )
        engine.pipeline.generate.return_value = SimpleNamespace(
            chunks=[SimpleNamespace(start_ts=0.0, end_ts=1.0, text=" Hey there.")],
            words=[_ov_word(0.1, 0.4, " Hey"), _ov_word(0.5, 0.8, " there.")],
            language="<|en|>",
        )
        segments, _ = engine.transcribe(np.zeros(16000, dtype=np.float32), language="en", word_timestamps=True)
        words = [w for seg in segments for w in (seg.words or [])]
        assert round(words[0].start, 3) == round(0.1 + lead, 3)
