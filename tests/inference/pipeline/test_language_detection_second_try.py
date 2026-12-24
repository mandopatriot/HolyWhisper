"""The language question's second try, on the whole file, when the samples gave no clear answer.

With the raw sound Bazarr sends it broke off, and its answer lacked ``language_code``, the field Bazarr reads.
"""

import wave
from types import SimpleNamespace

import numpy as np
import pytest

from modules.api.routes import asr
from modules.core import config, utils
from modules.inference.pipeline import language_detection
from modules.inference.pipeline import language_detection_core as core

RAW = ["-f", "s16le", "-ar", "16000", "-ac", "1"]
SOUND = b"\x01\x02" * 16000


@pytest.fixture(name="manager")
def fixture_manager(monkeypatch, tmp_path):
    """Samples that give no answer, and a second try that keeps what it was given to read."""
    seen = []

    def _whole(path):
        with wave.open(path, "rb") as wav:
            seen.append((path, wav.getframerate(), wav.getnchannels(), wav.readframes(wav.getnframes())))
        return {"language_code": "fr"}

    def _no_samples(*_):
        raise RuntimeError("no clear answer")

    (tmp_path / "temp").mkdir()
    monkeypatch.setattr(config, "get_temp_dir", lambda required_bytes=0: str(tmp_path / "temp"))
    monkeypatch.setattr(language_detection, "_step_create_montage", _no_samples)
    return SimpleNamespace(run_language_detection=_whole, seen=seen)


def test_raw_sound_is_read_as_what_it_is(manager, monkeypatch, tmp_path):
    """Not one sample of it changes, and the copy is gone afterwards."""
    raw = tmp_path / "upload.raw"
    raw.write_bytes(SOUND)
    monkeypatch.setattr(utils.THREAD_CONTEXT, "input_flags", RAW)
    assert language_detection._execute_batch_scan(str(raw), [0], manager, 1) == {"language_code": "fr"}
    [(path, *heard)] = manager.seen
    assert heard == [16000, 1, SOUND]
    assert path != str(raw)
    assert not list((tmp_path / "temp").iterdir())
    assert raw.exists()


def test_a_file_with_a_header_is_read_in_place(manager, monkeypatch, tmp_path):
    """A film from the library isn't copied."""
    film = tmp_path / "film.wav"
    with wave.open(str(film), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(SOUND)
    monkeypatch.setattr(utils.THREAD_CONTEXT, "input_flags", None)
    language_detection._execute_batch_scan(str(film), [0], manager, 1)
    assert manager.seen[0][0] == str(film)


def _detected(_audio):
    return "fr", 0.9, [("fr", 0.9), ("de", 0.0001)]


def _not_detected(_audio):
    raise RuntimeError("the engine can't say")


def _transcribed(*_args, **_kwargs):
    return None, SimpleNamespace(language="de", language_probability=0.8, all_language_probs=[("de", 0.8)])


@pytest.mark.parametrize(
    ("speech", "detect", "language", "confidence", "probabilities"),
    [
        ([{"start": 0.0, "end": 3.0}], _detected, "fr", 0.9, {"fr": 0.9}),
        ([{"start": 0.0, "end": 3.0}], _not_detected, "de", 0.8, {"de": 0.8}),
        ([], _detected, "und", 0.0, {}),
    ],
    ids=["the engine's detection", "a transcription in its place", "no speech"],
)
def test_all_fields_of_an_answer_name_the_same_language(monkeypatch, speech, detect, language, confidence, probabilities):
    """Bazarr reads language_code, HolySubtitles the first of the three that holds a code, and needs the confidence."""
    monkeypatch.setattr(core, "_get_ld_speech_ts", lambda _audio: speech)
    engine = SimpleNamespace(detect_language=detect, transcribe=_transcribed)
    answer = core.run_language_detection_core(engine, np.zeros(48000, dtype=np.float32))
    assert [answer[name] for name in ("language_code", "language", "detected_language")] == [language] * 3
    assert (answer["confidence"], answer["all_probabilities"]) == (confidence, probabilities)


@pytest.mark.parametrize(("heard", "written"), [("und", "en"), ("fr", "fr")])
def test_a_transcription_never_gets_und_as_its_language(monkeypatch, heard, written):
    """No speech heard: English as before, since "und" is no language to write in."""
    monkeypatch.setattr(asr, "_check_preemption", lambda: None)
    monkeypatch.setattr(asr.language_detection, "run_voting_detection", lambda *_: {"detected_language": heard})
    assert asr._detect_lang_if_needed(None, "a.wav") == written
