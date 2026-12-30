"""FW_EARLY_STOP_SEARCH in faster-whisper's own loop over the windows, with a made-up model: off against on.

Only where the library is installed. The model says what the script gives it, the loop, the lines and the word times are the
library's. A token's number is where it's heard in its window, in 50ths of a second, as a stamp counts.
"""

import dataclasses
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import fw_added_lines, fw_early_stop

END, BEGIN = 2000, 2001
FOUR_WINDOWS = 11000  # frames of 10 ms: the last one has 20 s


def _stamp(number):
    return BEGIN + number


SHORT, LONG = [_stamp(0), 20, 40, _stamp(100)], [_stamp(150), 160, 200, _stamp(250), _stamp(250), 300, 350, _stamp(1400)]
TWO = [_stamp(0), 50, _stamp(90), _stamp(90), 95, 190, _stamp(200)]
#: By window: what it answers, and with more patience. The second one's new line is heard before today's last word is over. The
#: third is unsure and asks again at a higher temperature.
ANSWERS = [
    {"today": SHORT, "patient": [*SHORT[:-1], _stamp(90), *LONG]},
    {"today": TWO, "patient": [_stamp(0), 51, _stamp(190), _stamp(210), 202, 300, _stamp(420)]},
    {"today": [_stamp(0), 70, 1440, _stamp(1470), _stamp(1470)], "unsure": True},
    {"today": SHORT, "patient": [*SHORT, *LONG]},
]


class _Model:
    """Stands in for CTranslate2's."""

    device, device_index, is_multilingual = "cpu", [0], True

    def __init__(self):
        self.window = -1
        self.asked = []

    def encode(self, _features, to_cpu=False):
        assert not to_cpu
        self.window += 1
        return self.window

    def generate(self, window, _prompts, patience=1.0, sampling_temperature=0.0, **_options):
        self.asked.append((window, patience, sampling_temperature))
        script = ANSWERS[window]
        unsure = script.get("unsure") and not sampling_temperature
        tokens, score = (script["patient"], -0.05) if patience > 1 else (script["today"], -9.0 if unsure else -0.1)
        return [SimpleNamespace(sequences_ids=[list(tokens)], scores=[score], no_speech_prob=0.0)]

    @staticmethod
    def align(_window, _start, texts, _frames, median_filter_width):
        """More text moves every word a little, as the real one does."""
        assert median_filter_width
        moved = len(texts[0]) // 3
        times = [*(token + moved for token in texts[0]), texts[0][-1] + moved + 15]
        return [SimpleNamespace(text_token_probs=[0.9] * len(texts[0]), alignments=list(enumerate(times)))]


def _tokenizer():
    def words(tokens):
        return [f" w{token}" for token in tokens], [[token] for token in tokens]

    says = SimpleNamespace(timestamp_begin=BEGIN, eot=END, sot_sequence=[2, 3], sot_prev=4, no_timestamps=5, split_to_word_tokens=words)
    says.decode = lambda tokens: "".join(f" w{token}" for token in tokens if token < END)
    return says


def _options(library):
    values = {field.name: None for field in dataclasses.fields(library.TranscriptionOptions)}
    values |= {"beam_size": 5, "best_of": 5, "patience": 1.0, "length_penalty": 1.0, "repetition_penalty": 1.0, "no_repeat_ngram_size": 3}
    values |= {"log_prob_threshold": -1.0, "no_speech_threshold": 0.6, "compression_ratio_threshold": 2.4, "temperatures": [0.0, 0.2]}
    values |= {"condition_on_previous_text": False, "max_initial_timestamp": 1.0, "word_timestamps": True, "multilingual": False}
    values |= {"without_timestamps": False, "clip_timestamps": "0", "prepend_punctuations": "([{-", "append_punctuations": ".,!?"}
    return library.TranscriptionOptions(**values)


@pytest.fixture(name="lines")
def fixture_lines(monkeypatch):
    """The library's lines for the four windows, with the switch on or off."""
    library = pytest.importorskip("faster_whisper.transcribe")
    monkeypatch.setattr(library, "get_ctranslate2_storage", lambda features: features)

    def decode(switch):
        monkeypatch.setattr(config_intel, "FW_EARLY_STOP_SEARCH", switch)
        kind = type("Whisper", (library.WhisperModel,), {"__init__": lambda self: None, "__del__": lambda self: None})
        fw_early_stop.listen_on(kind)
        whisper = kind()
        fw_early_stop.switch(whisper, "cuda", "large-v3")
        whisper.model, whisper.logger, whisper.max_length = _Model(), logging.getLogger("whisper"), 448
        whisper.feature_extractor = SimpleNamespace(nb_max_frames=3000, time_per_frame=0.01)
        whisper.input_stride, whisper.time_precision, whisper.frames_per_second, whisper.tokens_per_second = 2, 0.02, 100, 50
        features = np.ones((80, FOUR_WINDOWS + 1), dtype=np.float32)
        return list(whisper.generate_segments(features, _tokenizer(), _options(library), False)), whisper.model.asked

    return decode


def _fields(lines):
    """Everything but the running number, which counts the added lines too."""
    return [{**dataclasses.asdict(line), "id": 0} for line in lines]


def test_todays_lines_stay_to_the_letter(lines):
    """Text, tokens, times, words and scores, in the windows lines were added to and in the ones behind them."""
    (today, asked), (with_added, asked_more) = lines(False), lines(True)
    assert _fields(line for line in with_added if not fw_added_lines.is_added(line)) == _fields(today)
    more = [line.text for line in with_added if fw_added_lines.is_added(line)]
    assert more == [" w160 w200", " w300 w350", " w95 w190", " w202 w300", " w160 w200"]
    assert [call for call in asked_more if call[1] == 1.0] == asked
    assert [call[0] for call in asked_more if call[1] > 1] == [0, 1, 3]


def test_the_lines_stay_in_order(lines):
    """No line reaches into the next one, none lies behind the sound. Today's last one of the second window is shown once, and
    ends earlier."""
    found, _info = fw_added_lines.around(lambda result: result, (iter(lines(True)[0]), None))
    found, today = list(found), lines(False)[0]
    told = [(line, after) for line in found for after in today if line.text == after.text == " w95 w190"]
    assert [(line.start, line.end < after.end) for line, after in told] == [(told[0][1].start, True)]
    assert all(line.end <= after.start for line, after in zip(found, found[1:])) and found[-1].end <= FOUR_WINDOWS / 100
