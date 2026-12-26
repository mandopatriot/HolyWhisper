"""The language question's second try, on the whole file, when the samples gave no clear answer.

With the raw sound Bazarr sends it broke off, and its answer lacked ``language_code``, the field Bazarr reads.
"""

import contextlib
import errno
import re
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from modules.api.routes import asr
from modules.core import config, utils
from modules.core.process_exec import CommandTimeoutError
from modules.core.source_read import SourceReadError
from modules.inference.engines import inference_worker
from modules.inference.engines.worker_channel import WorkerTimeoutError
from modules.inference.pipeline import language_detection
from modules.inference.pipeline import language_detection_core as core
from modules.inference.runtime import model_manager
from modules.inference.stopping import JobAbandoned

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


def test_the_transcription_in_its_place_hears_what_the_scan_found(monkeypatch):
    """faster-whisper's own filter is stricter than the scan. Where it drops all of it, the library names silence's language."""

    def _filtered(_audio, vad_filter=True, **_options):
        language = "nn" if vad_filter else "de"
        return None, SimpleNamespace(language=language, language_probability=0.8, all_language_probs=[(language, 0.8)])

    monkeypatch.setattr(core, "_get_ld_speech_ts", lambda _audio: [{"start": 0.0, "end": 3.0}])
    engine = SimpleNamespace(detect_language=_not_detected, transcribe=_filtered)
    assert core.run_language_detection_core(engine, np.zeros(48000, dtype=np.float32))["language_code"] == "de"


@pytest.mark.parametrize(("heard", "written"), [("und", "en"), ("fr", "fr")])
def test_a_transcription_never_gets_und_as_its_language(monkeypatch, heard, written):
    """No speech heard: English as before, since "und" is no language to write in."""
    monkeypatch.setattr(asr, "_check_preemption", lambda: None)
    monkeypatch.setattr(asr.language_detection, "run_voting_detection", lambda *_: {"detected_language": heard})
    assert asr._detect_lang_if_needed(None, "a.wav") == written


def _fails(*_args, **_kwargs):
    raise RuntimeError("[GPU] out of memory")


def test_an_engine_that_can_neither_detect_nor_transcribe_gives_an_error(monkeypatch):
    """Not "no speech", and no guessed language: Bazarr would believe one, and the plugin would keep the other for a week."""
    monkeypatch.setattr(core, "_get_ld_speech_ts", lambda _audio: [{"start": 0.0, "end": 3.0}])
    engine = SimpleNamespace(detect_language=_fails, transcribe=_fails)
    with pytest.raises(RuntimeError, match="out of memory"):
        core.run_language_detection_core(engine, np.zeros(48000, dtype=np.float32))


class _ReadsLate:
    """INTEL-WHISPER's way: English and 1.0 stand there before anything is decoded, and an error shows only on reading."""

    def __init__(self, *decodes):
        self.decodes, self.closed = list(decodes), 0

    def detect_language(self, _audio):
        """The same card, so this one fails the same way."""
        language = self._decoded()
        return language, 1.0, [(language, 1.0)]

    def _decoded(self):
        answer = self.decodes.pop(0) if self.decodes else "fr"
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def transcribe(self, *_args, **_kwargs):
        """The segments, not decoded yet, and what is known before that."""
        info = SimpleNamespace(language="en", language_probability=1.0)

        def _segments():
            try:
                language = self._decoded()
                if language:
                    info.language = language
                    yield SimpleNamespace(text="Bonjour")
                    raise AssertionError("one segment is enough to know the language")
            finally:
                self.closed += 1

        return _segments(), info


_LOST = RuntimeError("[GPU] device lost")


def _check(engine):
    return core.run_language_detection_core(engine, np.zeros(48000, dtype=np.float32), skip_vad=True)


@pytest.mark.parametrize("second", [_LOST, None], ids=["fails too", "finds no text"])
def test_a_language_nobody_has_heard_is_not_an_answer(second):
    """What stands in the information before the first segment is a placeholder. Bazarr would believe its 1.0."""
    engine = _ReadsLate(_LOST, second)
    with pytest.raises(RuntimeError, match="device lost"):
        _check(engine)
    assert engine.closed == 1


def test_the_language_of_the_first_segment_counts():
    """And it has a vote, like a sample whose first check worked."""
    engine = _ReadsLate(_LOST, "fr")
    answer = _check(engine)
    assert (answer["language_code"], answer["confidence"], answer["all_probabilities"]) == ("fr", 1.0, {"fr": 1.0})
    assert engine.closed == 1


@pytest.fixture(name="samples")
def fixture_samples(monkeypatch):
    """Three samples of a film, checked in a worker or in this process. They bring one result each."""
    monkeypatch.setattr(core.vad, "decode_audio", lambda _path: np.zeros(3 * 30 * 16000, dtype=np.float32))
    monkeypatch.setattr(core.vad, "get_speech_timestamps", lambda *_args, **_kwargs: [{"start": 0.0, "end": 9.0}])

    def _in_a_worker(engine):
        monkeypatch.setitem(inference_worker._ENGINES, "unit", engine)
        return [event["result"] for event in inference_worker._detect_language_batch("unit", "film.wav", 3)]

    def _in_this_process(engine):
        return core.run_batch_language_detection_direct(engine, "film.wav", 3)

    return {"worker": _in_a_worker, "process": _in_this_process}


@pytest.mark.parametrize("place", ["worker", "process"])
@pytest.mark.parametrize("error", [_LOST, MemoryError("bad allocation"), Exception("onnxruntime: Fail")], ids=["card", "memory", "onnx"])
def test_a_sample_that_fails_leaves_the_others_their_vote(samples, place, error):
    """It has none itself. The film's language came from a single sample then, or from none. onnxruntime's errors are plain ones."""
    results = samples[place](_ReadsLate("fr", error, error, "de"))
    assert [result.get("language_code") for result in results] == ["fr", None, "de"]


@pytest.mark.parametrize("place", ["worker", "process"])
def test_a_client_that_leaves_is_no_failed_sample(samples, place):
    """The job ends there, with no further sample and no transcription in its place."""
    engine = _ReadsLate("fr", JobAbandoned(), "de")
    with pytest.raises(JobAbandoned):
        samples[place](engine)
    assert engine.decodes == ["de"]


@pytest.fixture(name="ask_about")
def fixture_ask_about(monkeypatch, tmp_path):
    """The whole-file check of a film of that many bytes, whose decode ends with ``error``."""

    def _ask(error, size):
        def _broken(*_args, **_kwargs):
            raise error

        film = tmp_path / "film.mkv"
        film.write_bytes(b"x" * size)
        monkeypatch.setattr(core.vad, "decode_audio", _broken)
        return core.run_language_detection_core(SimpleNamespace(), str(film), from_first_speech=True)

    return _ask


def test_a_folder_that_fails_is_not_a_film_without_speech(ask_about):
    """A later try can work, so the client hears of the folder, with a 503."""
    with pytest.raises(SourceReadError):
        ask_about(OSError(errno.EIO, "Input/output error"), 5000)


#: PyAV's error for damage FFmpeg has no name for. The class says nothing more, only where it comes from.
_Undefined = type("UndefinedError", (Exception,), {"__module__": "av.error"})


@pytest.mark.parametrize(
    ("error", "size"),
    [
        (ValueError("Invalid data found when processing input"), 5000),
        (OSError(errno.EIO, "Input/output error"), 300),
        (EOFError("End of file"), 5000),
        (PermissionError(errno.EPERM, "Operation not permitted"), 5000),
        (_Undefined("Error number -16976906 occurred"), 5000),
        (IndexError("tuple index out of range"), 5000),
    ],
    ids=["no media", "cut off in its first bytes", "cut off", "damaged", "damaged without a name", "no sound track"],
)
def test_a_file_that_is_broken_for_good_has_no_speech(ask_about, error, size):
    """An error would have Bazarr ask again and again. Each of these came from a file of that kind, read with the real library."""
    assert ask_about(error, size)["language_code"] == "und"


@pytest.mark.parametrize(
    "error",
    [
        MemoryError("no memory"),
        type("MemoryError", (MemoryError,), {"__module__": "av.error"})("Cannot allocate memory"),
        OSError(errno.EMFILE, "Too many open files"),
        FileNotFoundError(errno.ENOENT, "No such file"),
        ImportError("faster-whisper audio utilities not found."),
        CommandTimeoutError("timed out"),
    ],
    ids=["memory", "memory in FFmpeg", "open files", "film gone", "library", "time"],
)
def test_a_read_that_fails_on_the_server_is_no_film_without_speech(ask_about, error):
    """Nobody has listened, and /asr would write the film's subtitle in English. A later try can work."""
    with pytest.raises(Exception, match=re.escape(str(error))):
        ask_about(error, 5000)


def test_a_film_the_service_may_not_read_is_not_broken(ask_about):
    """Somebody can change that. Its first bytes can't be read either, so it isn't taken for a folder that fails."""
    with pytest.raises(core.vad.SpeechScanError, match="Permission denied"):
        ask_about(PermissionError(errno.EACCES, "Permission denied"), 0)


def test_a_speech_scan_that_fails_is_no_film_without_speech(monkeypatch, tmp_path):
    """The film was read, and the model that looks for speech gave up. Even with an error that would mean a broken film."""

    def _gives_up(*_args, **_kwargs):
        raise ValueError("onnxruntime: no memory")

    monkeypatch.setattr(core.vad, "decode_audio", lambda *_args, **_kwargs: np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(core.vad, "lazy_import_vad", lambda: (_gives_up, SimpleNamespace, None))
    with pytest.raises(core.vad.SpeechScanError, match="onnxruntime"):
        core.run_language_detection_core(SimpleNamespace(), str(tmp_path / "film.mkv"), from_first_speech=True)


class _HungCard:
    """A worker that never answers. Each call here is a wait of up to half an hour."""

    IS_ISOLATED_ENGINE = True

    def __init__(self):
        self.waits = 0

    def _wait(self, *_args, **_kwargs):
        self.waits += 1
        raise WorkerTimeoutError("no answer")

    detect_language = detect_language_batch = transcribe = _wait


@pytest.fixture(name="hung")
def fixture_hung(monkeypatch, tmp_path):
    """The card that hangs, and a film with speech for its three ways to find a language."""
    card, film = _HungCard(), tmp_path / "film.wav"
    film.write_bytes(b"RIFF")
    monkeypatch.setattr(model_manager, "model_lock_ctx", lambda: contextlib.nullcontext((card, "GPU")))
    monkeypatch.setattr(model_manager, "run_vocal_isolation_direct", lambda path, *_args, **_kwargs: path)
    monkeypatch.setattr(language_detection, "_step_create_montage", lambda *_: str(film))
    monkeypatch.setattr(language_detection, "_cleanup_batch_assets", lambda *_: None)
    monkeypatch.setattr(core.vad, "get_speech_timestamps_from_path", lambda *_args, **_kwargs: [{"start": 0.0, "end": 9.0}])
    return SimpleNamespace(card=card, film=str(film))


def test_a_card_that_hangs_is_waited_for_once(hung):
    """Not again for the whole file and for a transcription of it: an hour and a half, with everybody else behind it."""
    with pytest.raises(WorkerTimeoutError):
        language_detection.run_voting_detection(hung.film, model_manager)
    assert hung.card.waits == 1


def test_the_whole_file_is_not_transcribed_on_a_card_that_hangs(hung):
    """The second try itself, after samples without a clear answer."""
    with pytest.raises(WorkerTimeoutError):
        core.run_language_detection(hung.film)
    assert hung.card.waits == 1


def test_a_film_goes_on_when_the_card_hung_at_its_language(hung):
    """The transcription gets a new worker and finds the language itself."""
    assert asr._detect_lang_if_needed(None, hung.film) is None
    assert hung.card.waits == 1
