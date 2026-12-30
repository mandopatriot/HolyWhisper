"""The speech detector's times reach the subtitle layout through /asr, from the engine's worker too, and nothing else shows them.

So does the engine that answered: FASTER-WHISPER's lines start earlier where its own rule made them late, and INTEL-WHISPER's
where a line starts after its first word.
"""

import json
import re
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config, config_subtitles
from modules.inference import scheduler
from modules.inference.engines import isolated_engine, nemo_onnx_engine, nemo_runtime, worker_channel
from modules.inference.runtime import model_manager, unit_rest
from tests.inference.engines import nemo_fixtures, worker_fixtures
from tests.integration.concurrency.concurrency_fixtures import create_test_wav_file

ENGINES = ("FASTER-WHISPER", "INTEL-WHISPER", "PARAKEET")
UNIT = {"type": "CPU", "id": "CPU", "name": "Host CPU"}


@pytest.fixture(name="served", params=["in this process", "in the worker"])
def _served(request, client, monkeypatch, tmp_path):
    """``ask(output)`` sends the film to /asr, where ``engine`` answers. ``scans()`` counts the detector's runs, wherever the engine is."""
    state = SimpleNamespace(history=[], engine="INTEL-WHISPER")
    wav = create_test_wav_file(str(tmp_path / "a.wav"), duration_sec=4)
    here = worker_fixtures.fake_detector()
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", here)
    monkeypatch.setattr(config_subtitles, "SUBTITLE_READABILITY", frozenset({"pauses", "hold", "fragments"}))
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [UNIT])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr(model_manager, "MODEL_POOL", {})
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", state.history.append)
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path)])

    def _ask(output, route="/asr", more="", language="en"):
        return client.post(f"{route}?language={language}&output={output}&word_timestamps=true&local_path={wav}{more}")

    state.ask = _ask
    if request.param == "in this process":
        monkeypatch.setattr(model_manager, "_build_engine", lambda *_: worker_fixtures.ScanningEngine(state.engine))
        state.scans = lambda: here.runs
        yield state
        return
    channel = worker_channel.WorkerChannel(
        worker_fixtures.scanning_worker_main, name="scanning-worker", log_tag="Scan", call_timeout_sec=30.0, lock_warn_sec=30.0
    )
    monkeypatch.setattr(isolated_engine, "channel_for", lambda _key: channel)
    monkeypatch.setattr(model_manager, "_build_engine", lambda *_: isolated_engine.IsolatedEngine(state.engine, "m", UNIT))
    state.scans = lambda: here.runs + channel.call("scans")
    try:
        yield state
    finally:
        channel.shutdown()


@pytest.mark.parametrize("output", ["srt", "vtt"])
def test_a_line_stops_before_the_speech_the_detector_heard(served, output):
    """The tail would hold the line to 2.3 s. Somebody speaks at 2.24 s, so it goes 84 ms before that, after one scan."""
    answer = served.ask(output)
    assert answer.status_code == 200
    assert "00:00:01.000 --> 00:00:02.156" in answer.data.decode().replace(",", ".")
    assert served.scans() == 1


@pytest.mark.parametrize(("engine", "start"), [("FASTER-WHISPER", "00,692"), ("INTEL-WHISPER", "01,000"), ("PARAKEET", "01,000")])
def test_only_a_faster_whisper_line_starts_where_it_was_heard(served, engine, start):
    """Its first two words are equally long, and speech was heard at 0.992 s. The same words from another engine are taken as they are."""
    served.engine = engine
    assert served.ask("srt").data.decode().splitlines()[1] == f"00:00:{start} --> 00:00:02,156"


@pytest.mark.parametrize(("engine", "start"), [("INTEL-WHISPER", "01,000"), ("PARAKEET", "01,600")])
def test_only_an_intel_line_goes_back_to_a_first_word_before_it(served, engine, start):
    """The detector hears speech from the word at 1.0 s to the line's own start at 1.6 s. The JSON answer keeps that start."""
    served.engine = engine
    assert _first_start(served.ask("srt", more="&initial_prompt=late")) == start
    assert served.ask("json", more="&initial_prompt=late").json()["segments"][0]["start"] == 1.6


@pytest.mark.parametrize("engine", ENGINES)
def test_the_times_stay_out_of_the_answer_and_the_history(served, engine):
    """The JSON answer and the kept task have the transcript and nothing of the scan."""
    served.engine = engine
    answer = served.ask("json").json()
    assert (answer["segments"][0]["start"], answer["segments"][0]["words"][0]["start"]) == (1.0, 1.0)
    assert [segment["text"] for segment in answer["segments"]] == ["Good one."]
    kept = json.dumps([answer, served.history], default=str)
    assert "Good one." in json.dumps(served.history, default=str)
    assert "speech_starts" not in kept
    assert "heard_start" not in kept
    assert "2.24" not in re.findall(r"[\d.]+", kept)  # whole numbers: a time of day can hold these digits
    assert "voiced" not in kept


def _first_start(answer):
    """The seconds and milliseconds at which the first line of an .srt starts."""
    return answer.data.decode().splitlines()[1].split(" --> ")[0].removeprefix("00:00:")


@pytest.mark.parametrize("ask", [{"route": "/v1/audio/transcriptions"}, {"more": "&start_ms=0&end_ms=4000"}], ids=["OpenAI", "a part"])
def test_the_other_ways_to_ask_for_subtitles_do_the_same(served, ask):
    """They go through the same writer. The scan and the words of a part both count from its beginning."""
    served.engine = "FASTER-WHISPER"
    assert _first_start(served.ask("srt", **ask)) == "00,692"


@pytest.mark.parametrize("served", ["in this process"], indirect=True)
def test_a_line_from_parakeets_whisper_companion_stays(served, monkeypatch):
    """A language Parakeet can't do is decoded by FASTER-WHISPER, but the answer is Parakeet's and can hold its own lines as well."""
    whisper = worker_fixtures.ScanningEngine("FASTER-WHISPER")
    with mock.patch.object(nemo_runtime, "load", return_value=(nemo_fixtures.FakeModel(), "cpu")):
        parakeet = nemo_onnx_engine.NemoOnnxEngine("PARAKEET", UNIT, companion=whisper, cache_root="/cache")
    monkeypatch.setattr(model_manager, "_build_engine", lambda *_: parakeet)
    assert _first_start(served.ask("srt", language="ja")) == "01,000"
    assert served.scans() == 1


@pytest.mark.parametrize("served", ["in this process"], indirect=True)
@pytest.mark.parametrize(("engine", "start"), [("INTEL-WHISPER", "01,000"), ("FASTER-WHISPER", "00,692")])
def test_the_engine_that_did_the_job_counts(served, monkeypatch, engine, start):
    """The first unit can't load its engine, and the job goes on to another unit, whose engine can be another one."""
    units = [{"type": "CUDA", "id": "cuda:0", "name": "Card"}, {"type": "GPU", "id": "GPU", "name": "iGPU"}]
    asked = []

    def _build(_engine, _model, unit):
        asked.append(unit["id"])
        if len(asked) == 1:
            raise RuntimeError("CUDA failed with error out of memory")
        return worker_fixtures.ScanningEngine(engine)

    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", units)
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr(model_manager, "_build_engine", _build)
    try:
        assert _first_start(served.ask("srt")) == start
    finally:
        unit_rest.end_all(scheduler.STATE)
    assert len(set(asked)) == 2


def test_the_next_request_goes_by_its_own_engine(served):
    """Nothing of the request before is left, whichever engine answered it."""
    starts = []
    for engine in ("FASTER-WHISPER", "INTEL-WHISPER", "FASTER-WHISPER", "PARAKEET"):
        served.engine = engine
        model_manager.MODEL_POOL.clear()
        starts.append(_first_start(served.ask("srt")))
    assert starts == ["00,692", "01,000", "00,692", "01,000"]
