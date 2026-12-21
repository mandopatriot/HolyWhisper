"""SUNG_LINES_RECOVER: the tagger before the decode, the sung seconds handed to the engine, the tags reused after."""

import logging
from unittest import mock

import numpy as np
import pytest

from modules.core import config_sung, utils
from modules.inference.engines import extra_speech
from modules.inference.pipeline import sung_lines

MIX, STEM = "/tmp/mix.wav", "/tmp/stem.wav"
_LONG = np.zeros(700 * 16000, dtype=np.float32)
# Speech, Singing per 1 s step: speech, two sung seconds, a faint sung second (Singing 0.05), speech.
_STEPS = np.array([[0.6, 0.0], [0.01, 0.4], [0.02, 0.3], [0.001, 0.05], [0.5, 0.01]])


@pytest.fixture(autouse=True)
def _defaults():
    utils.THREAD_CONTEXT.request_json = {}
    with mock.patch.multiple(
        config_sung,
        SUNG_LINES="auto",
        SUNG_LINES_RATIO=-0.75,
        SUNG_LINES_RECOVER=0.1,
        SUNG_LINES_RECOVER_SPEECH=0.0,
        SUNG_LINES_MIN_AUDIO_SEC=600.0,
        SUNG_LINES_TAGGER_STEP_SEC=1.0,
    ):
        yield
    utils.THREAD_CONTEXT.request_json = {}


@pytest.fixture(name="tagger")
def _tagger():
    """Decoding and the tagger replaced: a 700 s file whose tags are _STEPS."""
    with (
        mock.patch.object(sung_lines.utils, "get_audio_duration", return_value=700.0),
        mock.patch.object(sung_lines.vad, "decode_audio", return_value=_LONG) as decode,
        mock.patch.object(sung_lines.sung_models, "tagger_weights", return_value={"w": 1}),
        mock.patch.object(sung_lines.sound_tagger, "tags", return_value=_STEPS) as tags,
    ):
        yield mock.Mock(decode=decode, tags=tags)


def test_sung_seconds_are_the_steps_sung_by_the_ratio_and_loud_enough_joined():
    """Steps 1-2 are sung and over the floor; step 3 is sung but under it; 0 and 4 are speech."""
    assert sung_lines.sung_seconds(_STEPS, -0.75, 0.1, 1.0) == [{"start": 1.0, "end": 3.0}]
    assert sung_lines.sung_seconds(_STEPS, -0.75, 0.02, 1.0) == [{"start": 1.0, "end": 4.0}]
    assert sung_lines.sung_seconds(_STEPS, -0.75, 0.1, 0.5) == [{"start": 0.5, "end": 1.5}]


def test_sung_seconds_with_gaps_are_separate_stretches():
    """A spoken step between two sung ones splits them."""
    steps = np.array([[0.01, 0.4], [0.6, 0.0], [0.01, 0.4]])
    assert sung_lines.sung_seconds(steps, -0.75, 0.1, 1.0) == [{"start": 0.0, "end": 1.0}, {"start": 2.0, "end": 3.0}]


def test_speech_seconds_are_the_stretches_of_a_second_or_more_over_the_floor_padded():
    """Steps 0 and 4 are speech over 0.5, each padded 0.5 s inside the 5 s; at 0.6 only step 0; half-second steps need two in a row."""
    assert sung_lines.speech_seconds(_STEPS, 0.5, 1.0) == [{"start": 0.0, "end": 1.5}, {"start": 3.5, "end": 5.0}]
    assert sung_lines.speech_seconds(_STEPS, 0.6, 1.0) == [{"start": 0.0, "end": 1.5}]
    assert not sung_lines.speech_seconds(_STEPS, 0.5, 0.5)
    assert sung_lines.speech_seconds(np.array([[0.4, 0.0], [0.4, 0.0], [0.0, 0.0]]), 0.3, 0.5) == [{"start": 0.0, "end": 1.5}]


def test_the_pad_joins_stretches_a_second_or_less_apart():
    """A shouted line the tagger hears in two pieces goes to the decoder whole (Cloverfield 1:22)."""
    steps = np.array([[0.5, 0.0], [0.1, 0.0], [0.5, 0.0], [0.1, 0.0], [0.1, 0.0], [0.1, 0.0], [0.5, 0.0]])
    assert sung_lines.speech_seconds(steps, 0.3, 1.0) == [{"start": 0.0, "end": 3.5}, {"start": 5.5, "end": 7.0}]


def test_speech_seconds_off_at_zero():
    """A floor of 0 hands on nothing, although every step has Speech at least 0."""
    assert not sung_lines.speech_seconds(_STEPS, 0.0, 1.0)


def test_prepare_hands_on_tagged_speech_joined_with_the_sung_seconds(tagger, caplog):
    """Speech at step 0, padded, joins the sung seconds 1-3; step 4 stays its own region."""
    with mock.patch.object(config_sung, "SUNG_LINES_RECOVER_SPEECH", 0.5), caplog.at_level(logging.INFO):
        prepared = sung_lines.prepare(MIX, STEM)
    assert prepared.regions == [{"start": 0.0, "end": 3.0}, {"start": 3.5, "end": 5.0}]
    assert "speech mask: 2 stretches, 4 s" in caplog.text


def test_prepare_recovers_speech_with_the_sung_seconds_off(tagger):
    """SUNG_LINES_RECOVER 0 and SUNG_LINES_RECOVER_SPEECH on: only the speech stretches."""
    with mock.patch.multiple(config_sung, SUNG_LINES_RECOVER=0.0, SUNG_LINES_RECOVER_SPEECH=0.5):
        prepared = sung_lines.prepare(MIX, STEM)
    assert prepared.regions == [{"start": 0.0, "end": 1.5}, {"start": 3.5, "end": 5.0}]


def test_prepare_tags_an_isolated_auto_request_before_the_decode(tagger, caplog):
    """The steps and the sung seconds come back, and the pause reaches the tagger."""
    pause = mock.Mock()
    with caplog.at_level(logging.INFO):
        prepared = sung_lines.prepare(MIX, STEM, pause)
    assert prepared.steps is _STEPS
    assert prepared.regions == [{"start": 1.0, "end": 3.0}]
    assert tagger.tags.call_args.args[2] is pause
    tagger.decode.assert_called_once_with(MIX)
    assert "[Sung] Sung seconds and tagged speech for the speech mask: 1 stretches, 2 s" in caplog.text


@pytest.mark.parametrize(
    ("recover", "mode", "stem"),
    [(0.0, "auto", STEM), (0.1, "never", STEM), (0.1, "always", STEM), (0.1, "auto", MIX), (0.1, "auto", None)],
)
def test_prepare_does_nothing_unless_auto_acts_and_recovery_is_on(tagger, recover, mode, stem):
    """Both recoveries off, another mode, or no vocal stem: nothing tagged, nothing handed on (with speech recovery on too)."""
    speech = 0.0 if recover == 0.0 else 0.3
    with mock.patch.multiple(config_sung, SUNG_LINES_RECOVER=recover, SUNG_LINES_RECOVER_SPEECH=speech, SUNG_LINES=mode):
        prepared = sung_lines.prepare(MIX, stem)
    assert prepared.steps is None and not prepared.regions
    tagger.tags.assert_not_called()


def test_short_audio_is_probed_once_for_the_whole_request(tagger):
    """Under SUNG_LINES_MIN_AUDIO_SEC: prepare probes, finds it short, and apply doesn't probe again."""
    segments = [{"start": 1.0, "end": 3.0, "text": "La la"}]
    with mock.patch.object(sung_lines.utils, "get_audio_duration", return_value=300.0) as probe:
        prepared = sung_lines.prepare(MIX, STEM)
        assert sung_lines.apply(segments, MIX, STEM, None, prepared) is segments
    assert prepared.short and prepared.steps is None
    assert probe.call_count == 1
    tagger.decode.assert_not_called()


def test_prepare_skips_an_engine_that_cannot_take_the_regions(tagger):
    """WHISPERX, Parakeet and the rest never receive the regions: nothing is tagged before their decode."""
    prepared = sung_lines.prepare(MIX, STEM, None, mock.Mock(engine_type="WHISPERX"))
    assert prepared.steps is None and not prepared.regions
    tagger.tags.assert_not_called()
    assert sung_lines.prepare(MIX, STEM, None, mock.Mock(engine_type="INTEL-WHISPER")).regions


@pytest.mark.parametrize(("probed", "decoded_sec"), [(0.0, 300), (700.0, 300)], ids=["probe-failed", "probe-long"])
def test_short_audio_found_by_the_decode_is_left_alone(tagger, probed, decoded_sec):
    """A probe that fails (0.0) or overstates the length: the decoded audio decides, and the tagger is skipped."""
    tagger.decode.return_value = np.zeros(decoded_sec * 16000, dtype=np.float32)
    with mock.patch.object(sung_lines.utils, "get_audio_duration", return_value=probed):
        prepared = sung_lines.prepare(MIX, STEM)
    assert prepared.short and prepared.steps is None
    tagger.decode.assert_called_once_with(MIX)
    tagger.tags.assert_not_called()


def test_a_failure_in_prepare_is_logged_and_recovers_nothing(tagger, caplog):
    """The transcription goes on with the speech mask as it is, and apply tags afterwards."""
    tagger.tags.side_effect = RuntimeError("tagger broke")
    with caplog.at_level(logging.WARNING):
        prepared = sung_lines.prepare(MIX, STEM)
    assert prepared.steps is None and not prepared.regions
    assert "[Sung] Sung lines not recovered: RuntimeError: tagger broke" in caplog.text


@pytest.mark.parametrize(
    ("engine", "handed"), [("INTEL-WHISPER", True), ("FASTER-WHISPER", True), ("WHISPERX", False), ("PARAKEET", False)]
)
def test_the_regions_go_only_to_an_engine_whose_mask_takes_them(engine, handed):
    """Another engine's transcribe would reject the keyword."""
    prepared = sung_lines.Prepared(steps=_STEPS, regions=[{"start": 1.0, "end": 3.0}])
    options = prepared.decode_options(mock.Mock(engine_type=engine))
    assert options == ({extra_speech.KEY: [{"start": 1.0, "end": 3.0}]} if handed else {})


def test_nothing_to_recover_hands_nothing():
    """An empty Prepared, or no sung seconds, adds no keyword."""
    assert not sung_lines.Prepared().decode_options(mock.Mock(engine_type="INTEL-WHISPER"))
    assert not sung_lines.Prepared(steps=_STEPS, regions=[]).decode_options(mock.Mock(engine_type="INTEL-WHISPER"))


def test_apply_reuses_the_steps_from_prepare(tagger):
    """The audio isn't decoded or tagged a second time."""
    segments = [{"start": 1.0, "end": 3.0, "text": "La la"}]
    with (
        mock.patch.object(sung_lines.sound_tagger, "segment_tags", return_value=np.array([[0.01, 0.4]])) as segment_tags,
        mock.patch.object(sung_lines.voice_embedder, "embed", return_value="voices"),
        mock.patch.object(sung_lines.sung_models, "voice_session", return_value="session"),
        mock.patch.object(sung_lines.sung_rule, "verdicts", return_value=["sung"]),
        mock.patch.object(config_sung, "SUNG_LINES_DROP_BACKGROUND", True),
    ):
        out = sung_lines.apply(segments, MIX, STEM, None, sung_lines.Prepared(steps=_STEPS))
    assert out == [{**segments[0], "sung": True}]
    assert segment_tags.call_args.args[0] is _STEPS
    tagger.tags.assert_not_called()
    assert tagger.decode.call_args_list == [mock.call(STEM)]  # the stem, for voices; never the mix


def test_without_the_drop_apply_decodes_nothing_after_prepare(tagger):
    """SUNG_LINES_DROP_BACKGROUND off (the default): the steps from prepare are all it needs, no stem decode."""
    segments = [{"start": 1.0, "end": 3.0, "text": "La la"}]
    with (
        mock.patch.object(config_sung, "SUNG_LINES_DROP_BACKGROUND", False),
        mock.patch.object(sung_lines.sound_tagger, "segment_tags", return_value=np.array([[0.01, 0.4]])),
    ):
        out = sung_lines.apply(segments, MIX, STEM, None, sung_lines.Prepared(steps=_STEPS))
    assert out == [{**segments[0], "sung": True}]
    tagger.tags.assert_not_called()
    tagger.decode.assert_not_called()
