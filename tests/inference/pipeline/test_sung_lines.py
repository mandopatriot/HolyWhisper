"""sung_lines: when the rule runs, what it loads, and what it does to the segments."""

import logging
from unittest import mock

import numpy as np
import pytest

from modules.core import config_sung, utils
from modules.inference.pipeline import sung_lines, sung_rule

MIX, STEM = "/tmp/mix.wav", "/tmp/stem.wav"
_LONG = np.zeros(700 * 16000, dtype=np.float32)


def _segments():
    """A spoken line and three sung ones, 100 s apart."""
    return [
        {"start": 0.0, "end": 5.0, "text": "Hello there."},
        {"start": 100.0, "end": 105.0, "text": "Life could be a dream", "words": [{"word": "Life"}]},
        {"start": 200.0, "end": 205.0, "text": "Real gone"},
        {"start": 300.0, "end": 305.0, "text": "La la la"},
    ]


_VERDICTS = [None, sung_rule.SCENE, sung_rule.BACKGROUND, sung_rule.SUNG]
_TAGS = np.array([[0.6, 0.0], [0.01, 0.05], [0.01, 0.05], [0.01, 0.05]])  # Speech, Singing: one spoken, three sung


@pytest.fixture(autouse=True)
def _defaults():
    utils.THREAD_CONTEXT.request_json = {}
    with mock.patch.multiple(
        config_sung,
        SUNG_LINES="auto",
        SUNG_LINES_RATIO=-0.75,
        SUNG_LINES_MATCH=0.35,
        SUNG_LINES_KEEP_SPEECH=0.15,
        SUNG_LINES_MIN_RUN_SEC=6.0,
        SUNG_LINES_MIN_AUDIO_SEC=600.0,
        SUNG_LINES_TAGGER_STEP_SEC=1.0,
        SUNG_LINES_DROP_BACKGROUND=True,
    ):
        yield
    utils.THREAD_CONTEXT.request_json = {}


@pytest.fixture(name="models")
def _models():
    """The pipeline with every model call replaced: decode, tagger, voices, rule."""
    with (
        mock.patch.object(sung_lines.utils, "get_audio_duration", return_value=700.0) as probe,
        mock.patch.object(sung_lines.vad, "decode_audio", return_value=_LONG) as decode,
        mock.patch.object(sung_lines.sung_models, "tagger_weights", return_value={"w": 1}) as weights,
        mock.patch.object(sung_lines.sung_models, "voice_session", return_value="session") as session,
        mock.patch.object(sung_lines.sound_tagger, "tags", return_value="steps") as tags,
        mock.patch.object(sung_lines.sound_tagger, "segment_tags", return_value=_TAGS) as segment_tags,
        mock.patch.object(sung_lines.voice_embedder, "embed", return_value="voices") as embed,
        mock.patch.object(sung_lines.sung_rule, "verdicts", return_value=list(_VERDICTS)) as verdicts,
    ):
        yield mock.Mock(
            probe=probe,
            decode=decode,
            weights=weights,
            session=session,
            tags=tags,
            segment_tags=segment_tags,
            embed=embed,
            verdicts=verdicts,
        )


def test_auto_on_an_isolated_request_drops_background_and_flags_the_rest(models):
    """Scene singing gets sung and scene, unjudged singing gets sung, background goes, speech is untouched."""
    segments = _segments()
    out = sung_lines.apply(segments, MIX, STEM)
    assert [seg["text"] for seg in out] == ["Hello there.", "Life could be a dream", "La la la"]
    assert out[0] is segments[0] and "sung" not in out[0]
    assert out[1] == {**segments[1], "sung": True, "scene": True}
    assert out[2] == {**segments[3], "sung": True}
    assert "sung" not in segments[1]  # the decoded segments are not changed in place
    models.tags.assert_called_once_with(_LONG, {"w": 1}, None, 1.0)
    models.segment_tags.assert_called_once_with("steps", segments, 1.0)
    assert [call.args[0] for call in models.decode.call_args_list] == [MIX, STEM]
    models.embed.assert_called_once_with(_LONG, segments, "session", None)
    assert models.verdicts.call_args.args[0] == segments
    assert models.verdicts.call_args.args[1] is _TAGS and models.verdicts.call_args.args[2] == "voices"


def test_the_rule_gets_the_configured_thresholds(models):
    """The four settings reach the rule; its fixed numbers stay."""
    settings = {"SUNG_LINES_RATIO": -1.0, "SUNG_LINES_MATCH": 0.5, "SUNG_LINES_KEEP_SPEECH": 1.0, "SUNG_LINES_MIN_RUN_SEC": 0.0}
    with mock.patch.multiple(config_sung, **settings):
        sung_lines.apply(_segments(), MIX, STEM)
    limits = models.verdicts.call_args.args[3]
    assert (limits.ratio, limits.match, limits.keep_speech, limits.min_run_sec) == (-1.0, 0.5, 1.0, 0.0)
    assert limits.speaker_sec == 30.0


def test_auto_leaves_a_request_that_did_not_isolate_alone_and_loads_nothing(models):
    """No stem, no voices: the same list back, with no decode and no model."""
    segments = _segments()
    assert sung_lines.apply(segments, MIX, MIX) is segments
    assert sung_lines.apply(segments, MIX, None) is segments
    models.decode.assert_not_called()
    models.weights.assert_not_called()


def test_auto_leaves_short_audio_alone_without_decoding_it(models, caplog):
    """A clip, or one piece of a file sent in pieces: one duration probe, then nothing."""
    models.probe.return_value = 120.0
    segments = _segments()
    with caplog.at_level(logging.INFO, logger=sung_lines.__name__):
        assert sung_lines.apply(segments, MIX, STEM) is segments
    models.probe.assert_called_once_with(MIX)
    models.decode.assert_not_called()
    models.weights.assert_not_called()
    assert "120 s of audio is too short" in caplog.text


def test_when_the_probe_cannot_tell_the_decoded_length_decides(models):
    """A duration of 0 is unknown: the audio is decoded, and still left alone if it is short."""
    models.probe.return_value = 0.0
    models.decode.return_value = np.zeros(120 * 16000, dtype=np.float32)
    segments = _segments()
    assert sung_lines.apply(segments, MIX, STEM) is segments
    models.decode.assert_called_once_with(MIX)
    models.weights.assert_not_called()
    models.decode.return_value = _LONG
    assert len(sung_lines.apply(segments, MIX, STEM)) == 3


def test_audio_that_decodes_to_nothing_is_too_short(models):
    """The probe could not tell and the decode is empty: left alone, with no model loaded."""
    models.probe.return_value = 0.0
    models.decode.return_value = np.zeros(0, dtype=np.float32)
    segments = _segments()
    assert sung_lines.apply(segments, MIX, STEM) is segments
    models.weights.assert_not_called()


def test_a_minimum_of_zero_judges_everything(models):
    """SUNG_LINES_MIN_AUDIO_SEC=0: even a short isolated clip goes through the rule."""
    models.probe.return_value = 30.0
    with mock.patch.object(config_sung, "SUNG_LINES_MIN_AUDIO_SEC", 0.0):
        assert len(sung_lines.apply(_segments(), MIX, STEM)) == 3


def test_always_flags_sung_lines_on_any_request_with_the_tagger_only(models):
    """Isolated or not, short or long: flags from the tagger, nothing dropped, no voice model."""
    models.verdicts.return_value = [None, sung_rule.SUNG, sung_rule.SUNG, sung_rule.SUNG]
    models.decode.return_value = np.zeros(120 * 16000, dtype=np.float32)
    with mock.patch.object(config_sung, "SUNG_LINES", "always"):
        out = sung_lines.apply(_segments(), MIX, MIX)
        isolated = sung_lines.apply(_segments(), MIX, STEM)
    assert [seg.get("sung") for seg in out] == [None, True, True, True] and len(isolated) == 4
    assert all("scene" not in seg for seg in out)
    models.embed.assert_not_called()
    models.session.assert_not_called()
    assert models.verdicts.call_args.args[2] is None
    assert [call.args[0] for call in models.decode.call_args_list] == [MIX, MIX]


def test_never_does_nothing(models):
    """The same list back, with nothing decoded."""
    segments = _segments()
    with mock.patch.object(config_sung, "SUNG_LINES", "never"):
        assert sung_lines.apply(segments, MIX, STEM) is segments
    models.decode.assert_not_called()


@pytest.mark.parametrize(
    ("setting", "request_value", "mode"), [("auto", "never", "never"), ("never", "always", "always"), ("never", "AUTO", "auto")]
)
def test_a_request_can_name_its_own_mode(setting, request_value, mode):
    """sung_lines on the request wins over the setting, in any case."""
    utils.THREAD_CONTEXT.request_json = {"sung_lines": request_value}
    with mock.patch.object(config_sung, "SUNG_LINES", setting):
        assert sung_lines.requested_mode() == mode


@pytest.mark.parametrize("request_json", [None, {}, {"sung_lines": None}, {"sung_lines": ""}, {"sung_lines": "sometimes"}])
def test_a_request_without_a_usable_mode_gets_the_setting(request_json):
    """Missing, empty or unknown values fall back to SUNG_LINES."""
    utils.THREAD_CONTEXT.request_json = request_json
    with mock.patch.object(config_sung, "SUNG_LINES", "always"):
        assert sung_lines.requested_mode() == "always"


def test_no_segments_or_no_audio_is_returned_as_it_came(models):
    """Nothing to judge, or nothing to judge it by."""
    assert sung_lines.apply([], MIX, STEM) == []
    segments = _segments()
    assert sung_lines.apply(segments, None, STEM) is segments
    models.decode.assert_not_called()


def test_a_failure_never_fails_the_transcription(models, caplog):
    """A model that cannot load, a decode error, anything: the segments come back as decoded."""
    models.weights.side_effect = RuntimeError("sung-lines model could not be provisioned")
    segments = _segments()
    with caplog.at_level(logging.WARNING, logger=sung_lines.__name__):
        assert sung_lines.apply(segments, MIX, STEM) is segments
    assert "Sung lines left as decoded: RuntimeError: sung-lines model could not be provisioned" in caplog.text


def test_the_outcome_is_logged_once(models, caplog):
    """One INFO line with the counts."""
    with caplog.at_level(logging.INFO, logger=sung_lines.__name__):
        sung_lines.apply(_segments(), MIX, STEM)
    summaries = [record.getMessage() for record in caplog.records if "segments sung" in record.getMessage()]
    assert len(summaries) == 1
    assert "3 of 4 segments sung: 1 scene singing, 1 background dropped, 1 unjudged" in summaries[0]


def test_the_requests_preemption_check_is_handed_to_the_tagger(models):
    """The tagger is the long step; it calls the check between batches."""
    pause = mock.Mock()
    sung_lines.apply(_segments(), MIX, STEM, pause)
    assert models.tags.call_args.args[2] is pause


def test_the_tagger_step_setting_reaches_both_the_tags_and_their_reading(models):
    """SUNG_LINES_TAGGER_STEP_SEC=0.5: tags every half second, read back at the same spacing."""
    with mock.patch.object(config_sung, "SUNG_LINES_TAGGER_STEP_SEC", 0.5):
        sung_lines.apply(_segments(), MIX, STEM)
    assert models.tags.call_args.args[3] == 0.5 and models.segment_tags.call_args.args[2] == 0.5


def test_with_nothing_sung_the_stem_is_not_decoded_and_no_voice_model_is_loaded(models):
    """A long isolated file with no singing costs the tagger only."""
    models.segment_tags.return_value = np.array([[0.6, 0.0]] * 4)
    models.verdicts.return_value = [None] * 4
    segments = _segments()
    assert sung_lines.apply(segments, MIX, STEM) == segments
    assert [call.args[0] for call in models.decode.call_args_list] == [MIX]
    models.session.assert_not_called()
    models.embed.assert_not_called()
    assert models.verdicts.call_args.args[2] is None


def test_the_preemption_check_reaches_the_voice_embedder_too(models):
    """Embedding a film's segments yields to priority requests as the tagger does."""
    pause = mock.Mock()
    sung_lines.apply(_segments(), MIX, STEM, pause)
    assert models.embed.call_args.args[3] is pause


def test_by_default_auto_marks_every_sung_line_and_drops_none(models):
    """SUNG_LINES_DROP_BACKGROUND off: an isolated request gets every sung line flagged, no voice model, nothing dropped."""
    models.verdicts.return_value = [None, sung_rule.SUNG, sung_rule.SUNG, sung_rule.SUNG]
    segments = _segments()
    with mock.patch.object(config_sung, "SUNG_LINES_DROP_BACKGROUND", False):
        out = sung_lines.apply(segments, MIX, STEM)
    assert [seg.get("sung") for seg in out] == [None, True, True, True]
    assert all("scene" not in seg for seg in out)
    assert models.verdicts.call_args.args[2] is None
    assert [call.args[0] for call in models.decode.call_args_list] == [MIX]
    models.session.assert_not_called()
    models.embed.assert_not_called()


def test_by_default_auto_still_leaves_requests_that_did_not_isolate_and_short_audio_alone(models):
    """Only the drop changes: which requests auto acts on stays the same."""
    segments = _segments()
    with mock.patch.object(config_sung, "SUNG_LINES_DROP_BACKGROUND", False):
        assert sung_lines.apply(segments, MIX, MIX) is segments
        models.probe.return_value = 120.0
        assert sung_lines.apply(segments, MIX, STEM) is segments
    models.weights.assert_not_called()
