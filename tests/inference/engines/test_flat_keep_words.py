"""FLAT_REDECODE_KEEP_WORDS: on by itself where the model runs on the processor, and how it gets on with the other repairs and a pause."""

import importlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from modules.core import config_intel
from modules.inference.engines import fw_flat_redecode, fw_last_frame, intel_beam, intel_engine, intel_loop_redecode, worker_runtime
from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine

FLAT = ["only dead men keep secrets", "you taught me that son", "fury why have you called"]
#: A second decode that lost the last line: 10 of 15 words are too few to replace the lines.
REFUSED = ["Only dead men keep secrets.", "You taught me that, son."]
DRESSED = ["Only dead men keep secrets.", "You taught me that, son.", "Fury why have you called"]
ENGLISH = SimpleNamespace(language="en", language_probability=0.99)


@dataclass
class Segment:
    """A faster-whisper segment."""

    start: float
    end: float
    text: str
    words: None = None


def _segments(texts):
    return [Segment(3.0 * at, 3.0 * at + 2.5, text) for at, text in enumerate(texts)]


def _chunks(texts):
    return [SimpleNamespace(start_ts=3.0 * at, end_ts=3.0 * at + 2.5, text=text) for at, text in enumerate(texts)]


@pytest.fixture(name="setting")
def _setting(monkeypatch):
    """Reads the settings again with FLAT_REDECODE_KEEP_WORDS as given, None for unset, and once more at the end."""

    def read(value):
        monkeypatch.delenv("FW_FLAT_REDECODE", raising=False)
        monkeypatch.delenv("FLAT_REDECODE_KEEP_WORDS", raising=False)
        if value is not None:
            monkeypatch.setenv("FLAT_REDECODE_KEEP_WORDS", value)
        importlib.reload(config_intel)

    yield read
    monkeypatch.undo()
    importlib.reload(config_intel)


def _on_faster_whisper(monkeypatch, device):
    """What FASTER-WHISPER writes on ``device`` when its second decode is refused."""
    monkeypatch.setattr(fw_flat_redecode, "_decode_audio", lambda *_: np.zeros(16000, dtype=np.float32))
    answers = [_segments(REFUSED), _segments(FLAT)]
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine.device, engine.model = device, SimpleNamespace(transcribe=lambda *_args, **_call: (iter(answers.pop()), ENGLISH))
    return [segment.text for segment in engine.transcribe("/film.wav", language="en")[0]]


def _on_intel(monkeypatch, device):
    """The same on INTEL-WHISPER."""
    monkeypatch.setattr(intel_beam, "generate", lambda *_: SimpleNamespace(chunks=_chunks(REFUSED), words=None, language="en"))
    result = SimpleNamespace(chunks=_chunks(FLAT), words=None, language="en")
    engine, config = SimpleNamespace(device=device, word_lead=0.0), SimpleNamespace(hotwords=None, language="<|en|>")
    audio = np.zeros(16000 * 20, dtype=np.float32)
    return [chunk.text for chunk in intel_loop_redecode.redecoded(engine, audio, config, result, masked=False).chunks]


@pytest.mark.parametrize(
    ("value", "on_the_processor", "on_a_card"),
    [(None, DRESSED, FLAT), ("", DRESSED, FLAT), ("true", DRESSED, DRESSED), ("false", FLAT, FLAT)],
    ids=["unset", "empty", "true", "false"],
)
def test_the_units_own_device_decides_until_somebody_sets_it(setting, monkeypatch, value, on_the_processor, on_a_card):
    """A server with a card can have processor units too, so it's the device of the engine that decodes, not the host's."""
    setting(value)
    assert _on_faster_whisper(monkeypatch, "cpu") == on_the_processor
    assert _on_faster_whisper(monkeypatch, "cuda") == on_a_card
    assert _on_intel(monkeypatch, "CPU") == on_the_processor
    assert _on_intel(monkeypatch, "GPU") == _on_intel(monkeypatch, "NPU") == on_a_card


def test_compose_leaves_the_choice_to_the_server():
    """docker-compose.yml passes an empty value on, which counts as unset."""
    compose = yaml.safe_load((Path(__file__).resolve().parents[3] / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "FLAT_REDECODE_KEEP_WORDS=${FLAT_REDECODE_KEEP_WORDS:-}" in compose["services"]["whisper-pro-asr"]["environment"]


def test_a_second_decode_that_ends_in_one_frame_still_gives_its_capitals(setting, monkeypatch):
    """The second decode is a clip, so its last window can be one frame too: no error, and nothing of that window comes in."""

    class Library:
        """faster-whisper's part: the first decode is the film, the second one times a full window and one of a single frame."""

        def __init__(self):
            self.decodes = 0

        def add_word_timestamps(self, _segments, _tokenizer, _encoder_output, num_frames, *_args, last_speech_timestamp):
            """It has no times to give for one frame."""
            return [step / 50 for step in range(num_frames // 2)][0] + last_speech_timestamp

        def transcribe(self, *_args, **_call):
            """The segments of all windows, as the library puts them together."""
            self.decodes += 1
            if self.decodes == 1:
                return iter(_segments(FLAT)), ENGLISH
            windows = [(3000, list(REFUSED)), (1, ["Thank you."])]
            for frames, texts in windows:
                self.add_word_timestamps([texts], None, None, frames, last_speech_timestamp=0.0)
            return iter(_segments([text for _, texts in windows for text in texts])), ENGLISH

    setting(None)
    fw_last_frame.skip(Library)
    monkeypatch.setattr(fw_flat_redecode, "_decode_audio", lambda *_: np.zeros(16000, dtype=np.float32))
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine.device, engine.model = "cpu", Library()
    assert [segment.text for segment in engine.transcribe("/film.wav", language="en")[0]] == DRESSED


def test_a_pause_during_the_second_decode_waits_for_the_lines_it_gives(setting, monkeypatch):
    """Every line of that piece comes out, with its capitals, and the next piece isn't begun."""
    asked, answers = [], [_chunks(REFUSED), _chunks(FLAT)]

    def _generate(*_args):
        lines = answers.pop()
        if not answers:  # the pause comes while the clip is decoded
            asked.append({"control": "pause"})
        return SimpleNamespace(chunks=lines, texts=["Line."], language="en", words=None, scores=[0.0])

    setting(None)
    monkeypatch.setattr(worker_runtime, "_STREAM", {"conn": SimpleNamespace(poll=lambda _: bool(asked), recv=asked.pop), "pause": False})
    monkeypatch.setattr(intel_engine.config, "INTEL_ASR_CHUNK_DURATION", 60)
    monkeypatch.setattr(intel_engine.IntelWhisperEngine, "_load_pipeline", lambda *_: None)
    monkeypatch.setattr(intel_beam, "generate", _generate)
    engine = intel_engine.IntelWhisperEngine("path", "CPU")
    config = SimpleNamespace(hotwords=None, num_beams=1, lang_to_id={"<|en|>": 50259})
    engine.pipeline = SimpleNamespace(get_generation_config=lambda: config)
    segments, _ = engine.transcribe(np.ones(120 * 16000, dtype=np.float32), language="en")
    heard = []
    with pytest.raises(worker_runtime.CancelledByParent):
        heard.extend(segment.text.strip() for segment in segments)
    assert (heard, answers) == (DRESSED, [])


def test_a_loop_and_a_stretch_without_words_are_still_only_replaced_whole(setting, monkeypatch):
    """They share the second decode's code, but a loop's lines are wrong, so they never keep their words."""
    setting("true")
    loop = [SimpleNamespace(start_ts=float(at), end_ts=at + 1.0, text="Thank you.") for at in range(8)]
    monkeypatch.setattr(intel_beam, "generate", lambda *_: SimpleNamespace(chunks=_chunks(["Thank you."] * 4), words=None, language="en"))
    result = SimpleNamespace(chunks=loop, words=None, language="en")
    engine, config = SimpleNamespace(device="CPU", word_lead=0.0), SimpleNamespace(hotwords=None, language="<|en|>")
    out = intel_loop_redecode.redecoded(engine, np.zeros(16000 * 8, dtype=np.float32), config, result, masked=False)
    assert [chunk.text for chunk in out.chunks] == ["Thank you."] * 8
