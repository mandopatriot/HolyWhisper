"""Which key the settings, log, clearing and history routes ask for, in each combination of keys."""

from unittest import mock

import pytest

# The settings, log and clearing routes, task history and detail, in each key mode:
# (keys set, request headers, expected status).
# The admin key when ADMIN_API_KEY is set, else API_KEY when set, else same-origin only.
_SAME_ORIGIN = {"Origin": "http://localhost", "Host": "localhost"}
KEY_MODES = [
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


@pytest.fixture(name="key_mode", params=KEY_MODES)
def _key_mode(request, monkeypatch):
    """Set the keys of one mode and return the headers to send and the status to expect."""
    keys, headers, expected = request.param
    for name in ("ADMIN_API_KEY", "API_KEY", "WHISPER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in keys.items():
        monkeypatch.setenv(name, value)
    return headers, expected


@pytest.mark.parametrize("path", ["/history", "/system/history", "/system/tasks/t1"])
def test_task_data_needs_the_strongest_key_set(client, path, key_mode):
    """History and task detail carry transcripts, logs and caller details."""
    headers, expected = key_mode
    with (
        mock.patch("modules.monitoring.history_manager.get_history", return_value=[{"task_id": "t"}]),
        mock.patch("modules.monitoring.telemetry.get_task_detail", return_value={"task_id": "t1"}),
    ):
        assert client.get(path, headers=headers).status_code == expected


@pytest.mark.parametrize("path", ["/settings", "/system/settings", "/logs/download"])
def test_settings_and_log_need_the_strongest_key_set(client, tmp_path, path, key_mode):
    """The dashboard reads both with the key typed in."""
    headers, expected = key_mode
    log = tmp_path / "whisper_pro.log"
    log.write_text("a line", encoding="utf-8")
    with mock.patch("modules.api.routes.system._resolve_log_path", return_value=str(log)):
        assert client.get(path, headers=headers).status_code == expected


@pytest.mark.parametrize("path", ["/settings", "/system/settings", "/system/history/clear", "/system/telemetry/clear", "/system/cleanup"])
def test_changes_need_the_strongest_key_set(client, path, key_mode):
    """Saving settings, clearing and cleaning up."""
    headers, expected = key_mode
    with (
        mock.patch("modules.api.routes.system._update_settings_impl", return_value={}),
        mock.patch("modules.api.routes.system.history_manager.clear_history"),
        mock.patch("modules.api.routes.system.telemetry_manager.clear_telemetry_history"),
        mock.patch("modules.api.routes.system.utils", **{"oldest_upload_sec.return_value": 0}),
    ):
        assert client.post(path, headers=headers).status_code == expected
