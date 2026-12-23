"""GET /metrics: off by default, behind the API key, and strict text format 0.0.4 with no client text in it."""

import re
import time
from collections import Counter
from unittest import mock

import pytest

from modules.core import config, config_metrics, utils
from modules.inference import scheduler, stopping
from modules.inference.runtime import concurrency, model_manager
from modules.monitoring import prometheus, telemetry

pytestmark = pytest.mark.usefixtures("reset_history_cache")

_NAME = r"[a-zA-Z_:][a-zA-Z0-9_:]*"
_LABEL = r'[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\\n]|\\["\\n])*"'
_SAMPLE = re.compile(rf"({_NAME})(?:\{{({_LABEL}(?:,{_LABEL})*)\}})? (-?\d+(?:\.\d+)?(?:e[+-]\d+)?)")
_HEAD = re.compile(rf"# HELP ({_NAME}) (\S[^\n]*)\n# TYPE (\S+) (counter|gauge|summary)\n")
_SUFFIXES = {"counter": {""}, "gauge": {""}, "summary": {"_sum", "_count"}}


def parse(text: str) -> dict[str, float]:
    """Every series and its value. Stricter than Prometheus: one HELP then one TYPE before each family's
    samples, no blank or stray line, no series twice, and only a counter (and all of them) named ``_total``."""
    assert text.endswith("\n")
    series, families = {}, re.split(r"(?=^# HELP )", text, flags=re.M)[1:]
    assert "".join(families) == text
    for family in families:
        head = _HEAD.match(family)
        assert head and head[1] == head[3], family
        assert (head[4] == "counter") == head[1].endswith("_total")
        for line in family.removeprefix(head[0]).splitlines():
            sample = _SAMPLE.fullmatch(line)
            assert sample, line
            assert sample[1].removeprefix(head[1]) in _SUFFIXES[head[4]], line
            key = line.rsplit(" ", 1)[0]
            assert key not in series, f"twice: {key}"
            series[key] = float(sample[3])
    names = [_HEAD.match(family)[1] for family in families]
    assert len(names) == len(set(names))
    return series


def page() -> dict[str, float]:
    """The current metrics, parsed."""
    return parse(prometheus.render(telemetry.get_minimal_stats()))


@pytest.fixture(autouse=True)
def fresh_counters(monkeypatch):
    """One CPU unit, and counters at zero."""
    monkeypatch.setattr(config, "HARDWARE_UNITS", [{"type": "CPU", "id": "CPU", "name": "Host CPU"}])
    monkeypatch.setattr(config, "ASR_ENGINE", "FASTER-WHISPER")
    for name in ("_JOBS", "_COMPLETED", "_JOB_SEC", "_AUDIO_SEC", "_BUSY"):
        monkeypatch.setattr(prometheus, name, Counter())
    monkeypatch.setattr(prometheus, "_HELD_SINCE", {})


def test_off_by_default_and_not_listed(client):
    """Nothing is served, or named in /help, until METRICS_ENABLED is on."""
    assert config_metrics.METRICS_ENABLED is False
    assert client.get("/metrics").status_code == 404
    assert "/metrics" not in client.get("/help").json()["endpoints"]


def test_on_it_takes_the_same_key_as_status(client, monkeypatch):
    """API_KEY guards it, as a header or the Bearer token Prometheus sends."""
    monkeypatch.setattr(config_metrics, "METRICS_ENABLED", True)
    monkeypatch.setenv("API_KEY", "scrape-key")
    assert client.get("/metrics").status_code == client.get("/status").status_code == 401
    answer = client.get("/metrics", headers={"Authorization": "Bearer scrape-key"})
    assert answer.status_code == 200
    assert answer.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
    assert parse(answer.data.decode())["holywhisper_jobs_queued"] == 0
    assert "/metrics" in client.get("/help").json()["endpoints"]


def test_a_job_is_counted_without_anything_the_client_sent():
    """A real pass through the scheduler: running, then completed, with its time, audio and unit."""
    model_manager.MODEL_POOL["CPU"] = mock.Mock(device="cpu")
    model_manager.PREPROCESSOR_POOL["CPU"] = mock.Mock()
    utils.THREAD_CONTEXT.request_json = {"language": "xx-secret", "local_path": "/tv/Secret Show/s01e01.mkv"}
    before = page()
    with model_manager.early_task_registration(task_type="Transcription", filename="Secret Show.mkv"):
        with concurrency.model_lock_ctx():
            model_manager.scheduler.update_task_metadata(video_duration=90.0, live_text="secret words")
            assert page()["holywhisper_jobs_running"] == 1
            held = prometheus.render(telemetry.get_minimal_stats())
    after = page()
    work = '{type="transcription",engine="FASTER-WHISPER",device="CPU"}'
    assert after['holywhisper_jobs_total{type="transcription",result="completed"}'] == 1
    assert after[f"holywhisper_job_duration_seconds_count{work}"] == 1
    assert after[f"holywhisper_job_audio_seconds_total{work}"] == 90
    assert after["holywhisper_jobs_running"] == 0
    assert set(before) == set(after), "every series is there before the first job"
    assert "secret" not in (held + prometheus.render(telemetry.get_minimal_stats())).lower()


@pytest.mark.parametrize("cut_off", [False, True])
def test_a_cancelled_job_counts_once_and_its_reason_stays_off_the_page(cut_off):
    """The client left, or a stop closed the job's record before its thread ended. Neither adds a time or a new label."""
    model_manager.MODEL_POOL["CPU"] = mock.Mock(device="cpu")
    model_manager.PREPROCESSOR_POOL["CPU"] = mock.Mock()
    before = page()
    with pytest.raises(stopping.JobAbandoned):
        with model_manager.early_task_registration(task_type="Transcription", filename="Secret Show.mkv"):
            with concurrency.model_lock_ctx():
                if cut_off:
                    model_manager.scheduler.update_task_metadata(status="cancelled", result={"error": "Cancelled: secret reason"})
                    scheduler.finalize_stale_task(utils.THREAD_CONTEXT.task_id)
                raise stopping.JobAbandoned
    after = page()
    busy = 'holywhisper_unit_busy_seconds_total{unit="CPU"}'
    changed = {name for name, value in after.items() if value != before[name]} - {busy}
    assert changed == {'holywhisper_jobs_total{type="transcription",result="cancelled"}'}
    time.sleep(0.01)
    assert set(after) == set(before) and page()[busy] == after[busy], "the unit is free again"
    assert after[changed.pop()] == 1


def test_failed_and_cancelled_jobs_count_but_add_no_time():
    """Only completed jobs feed the times, and a bad time never spoils a counter."""
    job = {"type": "Translation", "history_unit_id": "CPU", "active_elapsed_sec": 5.0, "video_duration": 60.0}
    for result in ("failed", "cancelled", "cancelled", "completed"):
        prometheus.job_ended(job | {"status": result})
    prometheus.job_ended(job | {"status": "completed", "active_elapsed_sec": None, "video_duration": float("nan")})
    prometheus.job_ended({"type": "sent by nobody", "status": "failed"})
    got = page()
    results = {
        result: got[f'holywhisper_jobs_total{{type="translation",result="{result}"}}'] for result in ("completed", "failed", "cancelled")
    }
    assert results == {"completed": 2, "failed": 1, "cancelled": 2}
    assert got['holywhisper_jobs_total{type="other",result="failed"}'] == 1
    work = '{type="translation",engine="FASTER-WHISPER",device="CPU"}'
    assert got[f"holywhisper_job_duration_seconds_sum{work}"] == 5
    assert got[f"holywhisper_job_audio_seconds_total{work}"] == 60


def test_busy_time_grows_while_a_unit_is_held(monkeypatch):
    """A film's hours show as they pass, not all at once when it ends."""
    clock = mock.Mock(return_value=100.0)
    monkeypatch.setattr(prometheus.time, "monotonic", clock)
    unit = concurrency.unit_choice.take_idle_unit(concurrency.scheduler.STATE.hw_pool)
    seen = []
    for now in (130.0, 160.0):
        clock.return_value = now
        seen.append(page()['holywhisper_unit_busy_seconds_total{unit="CPU"}'])
    concurrency.unit_choice.give_back(concurrency.scheduler.STATE.hw_pool, unit)
    clock.return_value = 500.0
    assert [*seen, page()['holywhisper_unit_busy_seconds_total{unit="CPU"}']] == [30, 60, 60]


def test_the_page_of_a_host_with_nvidia_and_intel_units(monkeypatch):
    """Somebody's Prometheus rules and dashboards name these. A device is where the job decodes, a unit is what it held."""
    units = [{"type": "CUDA", "id": "cuda:0"}, {"type": "GPU", "id": "GPU.0"}, {"type": "NPU", "id": "NPU"}, {"type": "CPU", "id": "CPU"}]
    monkeypatch.setattr(config, "HARDWARE_UNITS", units)
    monkeypatch.setattr(config, "engine_for_unit", lambda unit: {"CUDA": "FASTER-WHISPER"}.get(unit["type"], "INTEL-WHISPER"))
    monkeypatch.setattr(model_manager, "MODEL_POOL", {})
    kinds = ("transcription", "translation", "language_detection")
    runs = (("FASTER-WHISPER", "CUDA"), ("INTEL-WHISPER", "Intel GPU"), ("INTEL-WHISPER", "Intel NPU"), ("INTEL-WHISPER", "CPU"))
    work = [f'{{type="{kind}",engine="{engine}",device="{device}"}}' for kind in kinds for engine, device in runs]
    per_job = ("job_duration_seconds_count", "job_duration_seconds_sum", "job_audio_seconds_total")
    results = [f'{{type="{kind}",result="{end}"}}' for kind in (*kinds, "other") for end in ("completed", "failed", "cancelled")]
    assert page() == dict.fromkeys(
        [
            "holywhisper_jobs_queued",
            "holywhisper_jobs_running",
            *(f"holywhisper_jobs_total{labels}" for labels in results),
            *(f"holywhisper_{name}{labels}" for name in per_job for labels in work),
            *(f'holywhisper_unit_busy_seconds_total{{unit="{unit}"}}' for unit in ("cuda:0", "GPU.0", "NPU", "CPU")),
        ],
        0,
    )


def test_a_unit_id_is_escaped(monkeypatch):
    """Quotes, backslashes and line ends in a label value can't break the page."""
    monkeypatch.setattr(config, "HARDWARE_UNITS", [{"type": "CPU", "id": 'a"b\\c\nd', "name": "odd"}])
    assert page()['holywhisper_unit_busy_seconds_total{unit="a\\"b\\\\c\\nd"}'] == 0
