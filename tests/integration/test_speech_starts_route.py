"""The speech detector's times reach the subtitle layout through /asr, from the engine's worker too, and nothing else shows them."""

import json
import sys
from types import SimpleNamespace

import pytest

from modules.core import config_subtitles
from modules.inference import scheduler
from modules.inference.engines import isolated_engine, worker_channel
from modules.inference.runtime import model_manager
from tests.inference.engines import worker_fixtures
from tests.integration.concurrency.concurrency_fixtures import create_test_wav_file

UNIT = {"type": "CPU", "id": "CPU", "name": "Host CPU"}


@pytest.fixture(name="served", params=["in this process", "in the worker"])
def _served(request, client, monkeypatch, tmp_path):
    """``ask(output)`` sends the film to /asr. ``scans()`` counts the detector's runs, wherever the engine is."""
    state = SimpleNamespace(history=[])
    wav = create_test_wav_file(str(tmp_path / "a.wav"), duration_sec=4)
    here = worker_fixtures.fake_detector()
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", here)
    monkeypatch.setattr(config_subtitles, "SUBTITLE_READABILITY", frozenset({"pauses", "hold", "fragments"}))
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [UNIT])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    scheduler.STATE.engine_initialized = True
    monkeypatch.setattr(model_manager, "MODEL_POOL", {})
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", state.history.append)
    state.ask = lambda output: client.post(f"/asr?language=en&output={output}&word_timestamps=true&local_path={wav}")
    if request.param == "in this process":
        monkeypatch.setattr(model_manager, "_build_engine", lambda *_: worker_fixtures.ScanningEngine())
        state.scans = lambda: here.runs
        yield state
        return
    channel = worker_channel.WorkerChannel(
        worker_fixtures.scanning_worker_main, name="scanning-worker", log_tag="Scan", call_timeout_sec=30.0, lock_warn_sec=30.0
    )
    monkeypatch.setitem(isolated_engine._CHANNELS, "FASTER-WHISPER", channel)
    monkeypatch.setattr(model_manager, "_build_engine", lambda *_: isolated_engine.IsolatedEngine("FASTER-WHISPER", "m", UNIT))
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


def test_the_times_stay_out_of_the_answer_and_the_history(served):
    """The JSON answer and the kept task have the transcript and nothing of the scan."""
    answer = served.ask("json").json()
    assert [segment["text"] for segment in answer["segments"]] == ["Good one."]
    kept = json.dumps([answer, served.history], default=str)
    assert "Good one." in json.dumps(served.history, default=str)
    assert "speech_starts" not in kept
    assert "2.24" not in kept
