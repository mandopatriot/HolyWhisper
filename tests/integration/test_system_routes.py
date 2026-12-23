"""Integration tests for system-level routes."""

import json
import logging
import os
import re
from unittest import mock

import pytest

from modules.api.routes import system
from modules.core import config
from modules.inference.runtime import vad_threshold
from modules.monitoring import telemetry
from tests.conftest import FlaskCompatibleClient

_ADMIN_CSRF_HEADERS = {"Origin": "http://localhost", "Host": "localhost"}


def _admin_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Same-origin CSRF headers for unauthenticated admin integration tests."""
    headers = dict(_ADMIN_CSRF_HEADERS)
    if extra:
        headers.update(extra)
    return headers


def _unpack_response(resp):
    """Helper to handle Flask Response objects or tuples."""
    if isinstance(resp, tuple):
        return resp[0], resp[1]
    # If resp is a string (e.g. from direct function call return), mock a status_code
    if isinstance(resp, str):
        return resp, 200
    return resp, resp.status_code


def test_root_json(client):
    """Test health check JSON response."""
    response = client.get("/", headers={"Accept": "application/json"})
    assert response.status_code == 200
    data = json.loads(response.data)
    assert "status" in data
    assert data["status"] == "healthy"


def test_root_reports_the_build(client):
    """/ carries the image's build commit (config.IMAGE_BUILD); /status is covered in test_status_display_regression."""
    with mock.patch("modules.core.config.IMAGE_BUILD", "77203ff"):
        root = json.loads(client.get("/").data)
    assert root["build"] == "77203ff"


def test_root_html(client):
    """Test dashboard HTML response."""
    with mock.patch("modules.monitoring.dashboard.get_dashboard_html", return_value="<html></html>"):
        response = client.get("/", headers={"Accept": "text/html"})
        assert response.status_code == 200
        assert b"<html>" in response.data


def test_status_endpoint(client):
    """Test system status endpoint."""
    mock_data = {
        "telemetry": {"cpu": 10},
        "engines": {"whisper": {"status": "ready"}},
        "system": {"ram_usage_pct": 50, "gpu_load_pct": 0},
    }
    with mock.patch("modules.monitoring.dashboard.get_status_data", return_value=mock_data):
        response = client.get("/status")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "telemetry" in data
        assert "engines" in data


def test_settings_get(client):
    """Test retrieving system settings."""
    response = client.get("/system/settings", headers=_admin_headers())
    assert response.status_code == 200
    data = json.loads(response.data)
    assert "ASR_MODEL" in data
    assert "TELEMETRY_RETENTION_HOURS" in data
    assert "LOG_RETENTION_DAYS" in data


def test_settings_update(client, monkeypatch):
    """A retention change is applied, and shown by the next GET."""
    monkeypatch.setattr(config, "TELEMETRY_RETENTION_HOURS", 24)
    with mock.patch.dict("os.environ"), mock.patch("modules.core.logging_setup.update_log_retention") as mock_logs:
        payload = {"telemetry_retention_hours": 12, "log_retention_days": 5}
        response = client.post("/system/settings", data=json.dumps(payload), content_type="application/json", headers=_admin_headers())
        assert response.status_code == 200
        shown = client.get("/system/settings", headers=_admin_headers()).json()
    assert (shown["TELEMETRY_RETENTION_HOURS"], shown["LOG_RETENTION_DAYS"]) == (12, 5)
    mock_logs.assert_called_once_with(5)


@pytest.mark.parametrize("path", ["/system/settings", "/settings"])
@pytest.mark.parametrize("fixed", [{"ASR_MODEL": "small"}, {"ASR_DEVICE": "CPU"}, {"ASR_MODEL": None, "ASR_DEVICE": "nonsense"}])
def test_settings_refuse_the_model_and_the_device(client, monkeypatch, path, fixed):
    """The model and the device are read once, at the start: naming one is a 400, and nothing else in the request is applied."""
    for name in ("ASR_MODEL", "ASR_DEVICE", "VAD_THRESHOLD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "ASR_ENGINE", "FASTER-WHISPER")
    monkeypatch.setattr(config, "DEVICE", "CPU")
    payload = {"telemetry_retention_hours": 12, "log_retention_days": 5} | fixed
    with mock.patch.dict("os.environ"), mock.patch("modules.core.logging_setup.update_log_retention") as mock_logs:
        before = dict(os.environ)
        response = client.post(path, data=json.dumps(payload), content_type="application/json", headers=_admin_headers())
        assert dict(os.environ) == before
        # Setting ASR_MODEL here used to end the CPU turbo default, and its speech threshold of 0.3 with it.
        assert vad_threshold.for_engine("FASTER-WHISPER") == vad_threshold.CPU_TURBO_THRESHOLD
    assert response.status_code == 400
    assert "Set them in the container's environment and restart it" in response.json()["error"]
    mock_logs.assert_not_called()


def test_history_endpoint(client):
    """Test task history retrieval (same-origin, as the dashboard asks for it)."""
    with mock.patch("modules.monitoring.history_manager.get_history") as mock_history:
        mock_history.return_value = [{"task_id": "test"}]
        response = client.get("/system/history", headers=_admin_headers())
        assert response.status_code == 200
        data = json.loads(response.data)
        assert len(data) == 1
        assert data[0]["task_id"] == "test"


def test_stats_endpoint(client):
    """Test cumulative stats endpoint."""
    mock_data = {"telemetry": {"sessions": 5}, "system": {"ram_usage_pct": 50, "gpu_load_pct": 0}}
    with mock.patch("modules.monitoring.dashboard.get_status_data", return_value=mock_data):
        response = client.get("/system/stats")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "telemetry" in data


def test_download_logs(client, tmp_path, monkeypatch):
    """Test log download endpoint."""
    # The route reads config.LOG_DIR per request, so a temporary folder stands in for the real one.
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
    log_path = os.path.join(config.LOG_DIR, "whisper_pro.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("test log")

    response = client.get("/logs/download", headers=_admin_headers())
    assert response.status_code == 200
    assert b"test log" in response.data


def test_clear_history(client):
    """Test history clearing endpoint."""
    with mock.patch("modules.monitoring.history_manager.clear_history") as mock_clear:
        response = client.post("/system/history/clear", headers=_admin_headers())
        assert response.status_code == 200
        mock_clear.assert_called_once()


def test_cleanup_trigger(client):
    """Test manual cleanup trigger."""
    with (
        mock.patch("modules.core.utils.purge_temporary_assets") as mock_cleanup,
        mock.patch("modules.api.routes.system.scheduler.longest_job_sec", return_value=900.0),
    ):
        response = client.post("/system/cleanup", headers=_admin_headers())
        assert response.status_code == 200
        mock_cleanup.assert_called_once_with(900.0)


def test_system_routes_telemetry_alias(client):
    """Cover the telemetry/system alias logic in /status."""
    mock_data = {"telemetry": {"cpu": 5}}
    with mock.patch("modules.monitoring.dashboard.get_status_data", return_value=mock_data):
        response = client.get("/status")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["system"]["cpu"] == 5


def test_system_routes_system_alias(client):
    """Cover the system/telemetry alias logic in /status when telemetry is missing."""
    mock_data = {"system": {"cpu": 7}}
    with mock.patch("modules.monitoring.dashboard.get_status_data", return_value=mock_data):
        response = client.get("/status")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["telemetry"]["cpu"] == 7


def test_system_routes_render_dashboard(client):
    """Cover render_dashboard endpoint."""
    with mock.patch("modules.monitoring.dashboard.get_dashboard_html", return_value="<h1>Dashboard</h1>"):
        response = client.get("/dashboard")
        assert response.status_code == 200
        assert b"Dashboard" in response.data


def _logged_under_the_body_id(body: str, prefix: str, caplog, detail: str) -> None:
    """The body is exactly ``<prefix> (error id <8 hex>)``, and that id's log line carries ``detail``."""
    match = re.fullmatch(rf"{prefix} \(error id ([0-9a-f]{{8}})\)", body)
    assert match, body
    lines = [r.getMessage() for r in caplog.records if f"Error {match.group(1)} (HTTP" in r.getMessage()]
    assert len(lines) == 1 and detail in lines[0]


def test_system_routes_download_logs_error(client, caplog):
    """An unexpected error reading the log: 500 with a generic body; the detail is logged under its id."""
    with (
        mock.patch("os.path.exists", return_value=True),
        mock.patch("builtins.open", side_effect=OSError("Disk Error")),
        caplog.at_level(logging.DEBUG),
    ):
        response = client.get("/logs/download", headers=_admin_headers())
    assert response.status_code == 500
    _logged_under_the_body_id(json.loads(response.data)["error"], "Service error", caplog, "Disk Error")


def test_a_missing_log_file_is_a_404_without_its_path(client, caplog):
    """The log download keeps its 404 for a missing file, with a generic body; the path stays in the log."""
    with (
        mock.patch("os.path.exists", return_value=True),
        mock.patch("builtins.open", side_effect=FileNotFoundError("/app/data/logs/whisper.log")),
        caplog.at_level(logging.DEBUG),
    ):
        response = client.get("/logs/download", headers=_admin_headers())
    assert response.status_code == 404
    _logged_under_the_body_id(json.loads(response.data)["error"], "Not found", caplog, "/app/data/logs/whisper.log")


def test_a_settings_update_that_hits_a_missing_file_is_a_404(client, caplog):
    """The settings route maps FileNotFoundError to 404 like the log download, as API.md says."""
    with (
        mock.patch.object(system, "_update_settings_impl", side_effect=FileNotFoundError("/app/data/settings.json")),
        caplog.at_level(logging.DEBUG),
    ):
        response = client.post("/system/settings", data=json.dumps({"a": 1}), content_type="application/json", headers=_admin_headers())
    assert response.status_code == 404
    _logged_under_the_body_id(json.loads(response.data)["error"], "Not found", caplog, "/app/data/settings.json")


def test_system_routes_update_settings_missing_data(client):
    """Cover missing data in update_settings."""
    response = client.post("/system/settings", data=json.dumps({}), content_type="application/json", headers=_admin_headers())
    assert response.status_code == 400


def test_analytics_json(client):
    """Test the /analytics endpoint JSON response."""
    mock_analytics_data = {
        "cumulative": {
            "all_time": 100.0,
            "today": 10.0,
            "this_month": 50.0,
            "this_year": 100.0,
            "count_all_time": 5,
            "count_today": 1,
        },
        "daily": {"2026-05-26": {"count": 1, "duration": 10.0}},
    }
    with mock.patch("modules.monitoring.history_manager.get_analytics_data", return_value=mock_analytics_data):
        response = client.get("/analytics", headers={"Accept": "application/json"})
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["cumulative"]["count_all_time"] == 5
        assert "2026-05-26" in data["daily"]


def test_system_analytics_json(client):
    """Test the /system/analytics endpoint JSON response."""
    mock_analytics_data = {
        "cumulative": {
            "all_time": 100.0,
            "today": 10.0,
            "this_month": 50.0,
            "this_year": 100.0,
            "count_all_time": 5,
            "count_today": 1,
        },
        "daily": {"2026-05-26": {"count": 1, "duration": 10.0}},
    }
    with mock.patch("modules.monitoring.history_manager.get_analytics_data", return_value=mock_analytics_data):
        response_sys = client.get("/system/analytics", headers={"Accept": "application/json"})
        assert response_sys.status_code == 200
        data_sys = json.loads(response_sys.data)
        assert data_sys["cumulative"]["count_all_time"] == 5


def test_analytics_html(client):
    """Test /analytics endpoint HTML response."""
    with mock.patch("modules.monitoring.dashboard.get_analytics_html", return_value="<h1>Analytics</h1>"):
        response = client.get("/analytics", headers={"Accept": "text/html"})
        assert response.status_code == 200
        assert b"Analytics" in response.data

        response_sys = client.get("/system/analytics", headers={"Accept": "text/html"})
        assert response_sys.status_code == 200
        assert b"Analytics" in response_sys.data


def test_swagger_theme_static(client):
    """Test retrieving the custom swagger auto dark/light theme CSS."""
    response = client.get("/static/swagger-theme.css")
    assert response.status_code == 200
    assert b"prefers-color-scheme" in response.data


def test_clear_telemetry(client):
    """Test clearing telemetry history."""
    with mock.patch("modules.monitoring.telemetry_manager.clear_telemetry_history") as mock_clear:
        response = client.post("/system/telemetry/clear", headers=_admin_headers())
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        mock_clear.assert_called_once()


def test_clearing_telemetry_empties_the_charts(client, monkeypatch):
    """The charts are drawn from the points /status sends, and an answer being written keeps its own."""
    monkeypatch.setattr(telemetry, "TELEMETRY_HISTORY", telemetry.deque({"timestamp": float(at), "telemetry": {}} for at in range(5)))
    before = telemetry.get_service_stats()["telemetry_history"]
    assert client.post("/system/telemetry/clear", headers=_admin_headers()).status_code == 200
    assert (len(before), client.get("/status").json()["telemetry_history"]) == (5, [])


def test_update_settings_out_of_bounds_retention(client):
    """Test update_settings rejects retention values out of allowed bounds."""
    payload = {"telemetry_retention_hours": 9999}
    response = client.post("/system/settings", data=json.dumps(payload), content_type="application/json", headers=_admin_headers())
    assert response.status_code == 400

    payload_log = {"log_retention_days": 500}
    response_log = client.post("/system/settings", data=json.dumps(payload_log), content_type="application/json", headers=_admin_headers())
    assert response_log.status_code == 400


def test_admin_auth_enforcement_when_configured(client):
    """Test endpoints require ADMIN_API_KEY when configured."""
    with mock.patch.dict("os.environ", {"ADMIN_API_KEY": "super_secret"}, clear=False):
        # Without key -> 401
        res = client.post("/system/history/clear")
        assert res.status_code == 401

        # With wrong key -> 401
        res = client.post("/system/history/clear", headers={"X-API-Key": "wrong"})
        assert res.status_code == 401

        # With correct key -> 200
        with mock.patch("modules.monitoring.history_manager.clear_history"):
            res = client.post("/system/history/clear", headers={"X-API-Key": "super_secret"})
            assert res.status_code == 200


def test_update_settings_rejects_float_retention(client):
    """Non-integer retention values must be rejected."""
    payload = {"telemetry_retention_hours": 1.9}
    response = client.post("/system/settings", data=json.dumps(payload), content_type="application/json", headers=_admin_headers())
    assert response.status_code == 400


def test_status_requires_api_key_when_configured(client):
    """Documented API_KEY protection must apply to /status."""
    mock_data = {"telemetry": {}, "system": {}, "engines": {}}
    with (
        mock.patch.dict("os.environ", {"API_KEY": "secret"}, clear=False),
        mock.patch("modules.monitoring.dashboard.get_status_data", return_value=mock_data),
    ):
        denied = client.get("/status")
        assert denied.status_code == 401
        allowed = client.get("/status", headers={"X-API-Key": "secret"})
        assert allowed.status_code == 200


def test_cross_origin_admin_request_rejected(client):
    """Test cross-origin browser requests to destructive endpoints are rejected."""
    with mock.patch.dict("os.environ", {}, clear=True):
        headers = {
            "Origin": "https://attacker.evil.com",
            "Host": "whisper-pro.internal:9000",
        }
        res = client.post("/system/history/clear", headers=headers)
        assert res.status_code == 403
        data = json.loads(res.data)
        assert "Forbidden" in data["error"]


def test_admin_request_without_origin_or_referer_rejected(client):
    """Unauthenticated admin mutations must not succeed without Origin or Referer."""
    with mock.patch.dict("os.environ", {}, clear=True):
        res = client.post("/system/history/clear")
        assert res.status_code == 403
        data = json.loads(res.data)
        assert "Origin or Referer header required" in data["error"]


def test_update_settings_accepts_retention_values_at_ui_slider_cap(client: FlaskCompatibleClient, monkeypatch):
    """Backend allows retention values at the dashboard UI slider max (720h/90d)."""
    monkeypatch.setattr(config, "TELEMETRY_RETENTION_HOURS", 24)
    with mock.patch("modules.core.config.update_env") as mock_update:
        payload = {"telemetry_retention_hours": 720, "log_retention_days": 90}
        response = client.post("/system/settings", data=json.dumps(payload), content_type="application/json", headers=_admin_headers())
        assert response.status_code == 200
        updated_values = {call.args[0]: call.args[1] for call in mock_update.call_args_list}
        assert updated_values == {"TELEMETRY_RETENTION_HOURS": 720, "LOG_RETENTION_DAYS": 90}


@pytest.mark.parametrize(
    "setting",
    [
        ("TELEMETRY_RETENTION_HOURS", "0", 24, 1, 720),
        ("TELEMETRY_RETENTION_HOURS", "721", 24, 1, 720),
        ("LOG_RETENTION_DAYS", "0", 7, 1, 90),
        ("LOG_RETENTION_DAYS", "91", 7, 1, 90),
    ],
)
def test_parse_int_setting_uses_fallback_for_out_of_range_values(setting, monkeypatch):
    """Dashboard settings never expose invalid environment retention values."""
    env_key, raw_value, fallback, minimum, maximum = setting
    monkeypatch.setenv(env_key, raw_value)
    parse_int_setting = getattr(system, "_parse_int_setting")
    assert parse_int_setting(env_key, fallback, minimum, maximum) == fallback


def test_update_settings_rejects_retention_one_above_backend_max(client: FlaskCompatibleClient):
    """Values just past the backend's allowed range (720h/90d) must still be rejected."""
    response = client.post(
        "/system/settings",
        data=json.dumps({"telemetry_retention_hours": 721}),
        content_type="application/json",
        headers=_admin_headers(),
    )
    assert response.status_code == 400

    response_log = client.post(
        "/system/settings",
        data=json.dumps({"log_retention_days": 91}),
        content_type="application/json",
        headers=_admin_headers(),
    )
    assert response_log.status_code == 400


@pytest.mark.parametrize(
    "field,value",
    [
        ("telemetry_retention_hours", 0),
        ("telemetry_retention_hours", -1),
        ("log_retention_days", 0),
        ("log_retention_days", -1),
    ],
)
def test_update_settings_rejects_zero_and_negative_retention(client: FlaskCompatibleClient, field: str, value: int):
    """Retention values below the minimum of 1 must be rejected, for both fields."""
    response = client.post(
        "/system/settings",
        data=json.dumps({field: value}),
        content_type="application/json",
        headers=_admin_headers(),
    )
    assert response.status_code == 400


def test_update_settings_rejects_boolean_retention(client: FlaskCompatibleClient):
    """Booleans must not be silently coerced into valid ints for retention fields."""
    response = client.post(
        "/system/settings",
        data=json.dumps({"telemetry_retention_hours": True}),
        content_type="application/json",
        headers=_admin_headers(),
    )
    assert response.status_code == 400

    response_log = client.post(
        "/system/settings",
        data=json.dumps({"log_retention_days": True}),
        content_type="application/json",
        headers=_admin_headers(),
    )
    assert response_log.status_code == 400


def test_update_settings_rejects_non_dict_json_body(client: FlaskCompatibleClient):
    """A JSON array/scalar body must be rejected as malformed rather than crash."""
    response = client.post(
        "/system/settings",
        data=json.dumps([1, 2, 3]),
        content_type="application/json",
        headers=_admin_headers(),
    )
    assert response.status_code == 400
    data = json.loads(response.data)
    assert "Malformed JSON" in data["error"]


def test_update_settings_rejects_malformed_json_body(client: FlaskCompatibleClient):
    """Invalid JSON syntax must be rejected with 400, not a 500."""
    response = client.post(
        "/system/settings",
        data="{not valid json",
        content_type="application/json",
        headers=_admin_headers(),
    )
    assert response.status_code == 400
    data = json.loads(response.data)
    assert "Malformed JSON" in data["error"]


# Task history and detail, in each key mode: (keys set, request headers, expected status).
# The admin key when ADMIN_API_KEY is set, else API_KEY when set, else same-origin only: never
# weaker than API_KEY alone, which guarded /history before.
_SAME_ORIGIN = dict(_ADMIN_CSRF_HEADERS)
TASK_DATA_MODES = [
    ({"ADMIN_API_KEY": "admin-secret", "API_KEY": "api-secret"}, {}, 401),
    ({"ADMIN_API_KEY": "admin-secret", "API_KEY": "api-secret"}, _SAME_ORIGIN, 401),
    ({"ADMIN_API_KEY": "admin-secret", "API_KEY": "api-secret"}, {"X-API-Key": "api-secret"}, 401),
    ({"ADMIN_API_KEY": "admin-secret", "API_KEY": "api-secret"}, {"X-API-Key": "admin-secret"}, 200),
    ({"API_KEY": "api-secret"}, {}, 401),
    ({"API_KEY": "api-secret"}, _SAME_ORIGIN, 401),
    ({"API_KEY": "api-secret"}, {"X-API-Key": "api-secret"}, 200),
    ({}, {}, 403),
    ({}, _SAME_ORIGIN, 200),
]


@pytest.mark.parametrize("path", ["/history", "/system/history", "/system/tasks/t1"])
@pytest.mark.parametrize("mode", TASK_DATA_MODES)
def test_task_data_needs_the_strongest_key_set(client, monkeypatch, path, mode):
    """History and task detail carry transcripts, logs and caller details."""
    keys, headers, expected = mode
    for name in ("ADMIN_API_KEY", "API_KEY", "WHISPER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in keys.items():
        monkeypatch.setenv(name, value)
    with (
        mock.patch("modules.monitoring.history_manager.get_history", return_value=[{"task_id": "t"}]),
        mock.patch("modules.monitoring.telemetry.get_task_detail", return_value={"task_id": "t1"}),
    ):
        assert client.get(path, headers=headers).status_code == expected


def test_status_shows_only_the_public_task_fields(client):
    """/status keeps what the dashboard counters and the plugin need, and nothing private."""
    task = {
        "task_id": "t1",
        "type": "ASR",
        "status": "active",
        "stage": "Transcribing",
        "progress": 40,
        "unit_id": "GPU.0",
        "video_duration": 120.0,
        "start_time": 1.0,
        "filename": "/media/shows/Episode 1/window-003.mka",
        "live_text": "secret words",
        "logs": ["a log line"],
        "result": {"text": "transcript"},
        "caller_info": {"ip": "10.0.0.5"},
        "request_json": {"local_path": "/media/shows/x.mkv"},
        "source_path": "/media/shows/x.mkv",
    }
    stats = {"tasks": [task], "history": [{"task_id": "old"}], "system": {}, "source": "s", "licence": "l"}
    with mock.patch("modules.monitoring.dashboard.get_status_data", return_value=stats):
        data = json.loads(client.get("/status").data)
    assert "history" not in data
    assert data["source"] == "s" and data["licence"] == "l"  # AGPL-3.0 section 13
    shown = data["tasks"][0]
    assert set(shown) <= set(system.status_view.PUBLIC_TASK_FIELDS)
    assert shown["filename"] == "window-003.mka"
    assert {shown["status"], shown["video_duration"]} == {"active", 120.0}
    for private in ("live_text", "logs", "result", "caller_info", "request_json", "source_path"):
        assert private not in shown


def test_status_reduces_a_windows_path_to_its_base_name():
    """A filename with Windows separators is reduced too."""
    assert system.status_view.public_task({"filename": "C:\\media\\clip.wav"})["filename"] == "clip.wav"


def test_task_detail_returns_the_live_task(client):
    """One active task's live text and logs, for the dashboard's live panel."""
    detail = {"task_id": "t1", "live_text": "words", "logs": ["l1"]}
    with mock.patch("modules.monitoring.telemetry.get_task_detail", return_value=detail):
        response = client.get("/system/tasks/t1", headers=_admin_headers())
        assert response.status_code == 200
        assert json.loads(response.data) == detail
    with mock.patch("modules.monitoring.telemetry.get_task_detail", return_value=None):
        assert client.get("/system/tasks/nope", headers=_admin_headers()).status_code == 404


def test_task_detail_reads_the_live_task(monkeypatch):
    """get_task_detail finds the task by id in the live snapshot, and None for an unknown id."""
    monkeypatch.setattr(telemetry, "_get_dashboard_tasks_snapshot", lambda: [{"task_id": "t1", "live_text": "w", "logs": ["l"]}])
    assert telemetry.get_task_detail("t1") == {"task_id": "t1", "live_text": "w", "logs": ["l"]}
    assert telemetry.get_task_detail("t2") is None
