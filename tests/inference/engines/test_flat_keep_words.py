"""FLAT_REDECODE_KEEP_WORDS: on by itself where the model runs on the processor, and how it gets on with the other repairs and a pause."""

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from modules.core import config_intel, subtitle_layout
from modules.inference.engines import (
    fw_flat_redecode,
    fw_last_frame,
    intel_beam,
    intel_engine,
    intel_flat_redecode,
    intel_loop_redecode,
    intel_words,
    worker_runtime,
)
from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine

FLAT = ["every old boat needs paint", "you lent me that cup", "marta why have you stopped"]
#: A second decode that lost the last line: 10 of 15 words are too few to replace the lines.
REFUSED = ["Every old boat needs paint.", "You lent me that, cup."]
DRESSED = ["Every old boat needs paint.", "You lent me that, cup.", "Marta why have you stopped"]
ENGLISH = SimpleNamespace(language="en", language_probability=0.99)


@dataclass
class Word:
    """A faster-whisper word."""

    start: float
    end: float
    word: str


@dataclass
class Segment:
    """A faster-whisper segment."""

    start: float
    end: float
    text: str
    words: list[Word] | None = None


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


#: A good line with marks in its middle, then a stretch without any. (text, start, end), and its words a third of a second apart.
SENATOR = "Mr. Smith told the U.S. senator at 5 p.m. on Monday."
SPOKEN = [(SENATOR, 0.0, 9.0), *((text, 9.0 + 3 * at, 12.0 + 3 * at) for at, text in enumerate(FLAT))]
HEARD = f"{SENATOR} {' '.join(REFUSED)}"


def _spoken():
    """The words of SPOKEN, line by line. The good line has a pause of 4 s after "senator"."""
    lines = []
    for text, start, _ in SPOKEN:
        pause = [4.0 if start == 0 and at > 5 else 0.0 for at in range(len(text.split()))]
        lines.append(
            [
                Word(start + at / 3 + more, start + at / 3 + more + 0.3, f" {word}")
                for at, (word, more) in enumerate(zip(text.split(), pause))
            ]
        )
    return lines


def _laid_out(lines):
    """The subtitle's cues for ``(start, end, text, words)`` lines, and whether every line's own word times were used."""
    segments = [
        {"start": start, "end": end, "text": text.strip(), "words": [{"start": w.start, "end": w.end, "word": w.word} for w in words]}
        for start, end, text, words in lines
    ]
    cues = subtitle_layout.lay_out(segments, max_line_width=42, max_lines=2)
    return [(cue["start"], cue["end"], cue["text"].lower().replace(".", "").replace(",", "")) for cue in cues]


def _dressed_by_faster_whisper():
    """The lines of FASTER-WHISPER after a second decode that was refused."""
    held = [Segment(start, end, f" {text}", words) for (text, start, end), words in zip(SPOKEN, _spoken())]
    out = list(fw_flat_redecode.repaired(iter(held), lambda *_: [Segment(0.0, 18.0, HEARD)], keep_words=True))
    return [(segment.start, segment.end, segment.text, segment.words) for segment in out]


def _dressed_by_intel(monkeypatch, moved=None):
    """The same of INTEL-WHISPER, with the word times its engine attaches. ``moved``: {place among all words: its start}."""
    words = [SimpleNamespace(start_ts=w.start, end_ts=w.end, word=w.word) for line in _spoken() for w in line]
    for place, start in (moved or {}).items():
        words[place].start_ts, words[place].end_ts = start, start + 0.3
    second = SimpleNamespace(chunks=[SimpleNamespace(start_ts=0.0, end_ts=18.0, text=HEARD)], words=None, language="en")
    monkeypatch.setattr(intel_beam, "generate", lambda *_: second)
    monkeypatch.setattr(config_intel, "FLAT_REDECODE_KEEP_WORDS", True)
    first = SimpleNamespace(chunks=[SimpleNamespace(start_ts=a, end_ts=b, text=f" {t}") for t, a, b in SPOKEN], words=words, language="en")
    config = SimpleNamespace(hotwords=None, language="<|en|>")
    out = intel_flat_redecode.repair(SimpleNamespace(word_lead=0.0), np.zeros(16000 * 20, dtype=np.float32), config, first)
    segments = [SimpleNamespace(start=c.start_ts, end=c.end_ts, text=c.text) for c in out.chunks]
    return [(s.start, s.end, s.text, s.words) for s in intel_words.on_timeline(segments, intel_words.words_from_result(out, lead=0.0), 0.0)]


def _words(line):
    return "".join(word.word for word in line[3])


@pytest.mark.parametrize("engine", ["FASTER-WHISPER", "INTEL-WHISPER"])
def test_the_good_line_before_the_stretch_keeps_its_words_and_its_times(monkeypatch, engine):
    """It's only decoded again to begin on a sentence. "U.S. senator" became "Senator" and "p.m." became "p.M.", and with a word that
    isn't as in its text a line loses all its word times: its second half came seconds too early and was gone before it was said."""
    before = [(start, end, text, words) for (text, start, end), words in zip(SPOKEN, _spoken())]
    lines = _dressed_by_faster_whisper() if engine == "FASTER-WHISPER" else _dressed_by_intel(monkeypatch)
    assert _words(lines[0]).strip() == lines[0][2].strip() == SENATOR
    assert [line[2].strip() for line in lines[1:]] == [
        "Every old boat needs paint.",
        "You lent me that, cup.",
        "Marta why have you stopped",
    ]
    assert [_words(line).strip() for line in lines] == [line[2].strip() for line in lines]
    assert _laid_out(lines[:1]) == _laid_out(before[:1])


def test_on_intel_a_word_timed_outside_its_line_goes_with_its_line(monkeypatch):
    """The decoder's word times and its lines' times disagree at the edges: here the last word of the stretch starts after its line's
    end. The line said "Stopped." and the word "stopped", and with that the whole line lost its word times."""
    last = sum(len(line) for line in _spoken()) - 1
    monkeypatch.setattr(sys.modules[__name__], "HEARD", f"{SENATOR} {' '.join(REFUSED)} Marta, why have you stopped?")
    lines = _dressed_by_intel(monkeypatch, {last: 18.05})
    assert [_words(line).strip() for line in lines] == [line[2].strip() for line in lines]
    assert lines[-1][2].strip() == "Marta, why have you stopped?" and lines[-1][3][-1].start == 18.05
