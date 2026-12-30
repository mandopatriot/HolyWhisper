"""What the dashboard is told about a running job's isolation, by /status and by the job's own detail."""

import json
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.api.routes import system
from modules.monitoring import telemetry


def test_a_running_job_shows_what_became_of_its_isolation(monkeypatch):
    """The reason for a skipped one can name a folder, so only the detail has it."""
    monkeypatch.setenv("ADMIN_API_KEY", "admin")
    app = FastAPI()
    app.include_router(system.router)
    client = TestClient(app, headers={"X-API-Key": "admin"})
    reasons = {"isolation_cpu_reason": "NVIDIA RTX ran out of memory", "isolation_skip_reason": "/data/temp is full"}
    task = {"task_id": "t1", "isolation": "cpu", "live_text": "w", "logs": []} | reasons
    with mock.patch("modules.monitoring.dashboard.get_status_data", return_value={"tasks": [task]}):
        (shown,) = json.loads(client.get("/status").content)["tasks"]
    assert shown == {"task_id": "t1", "isolation": "cpu", "isolation_cpu_reason": "NVIDIA RTX ran out of memory"}
    with mock.patch.object(telemetry, "_get_dashboard_tasks_snapshot", return_value=[task]):
        assert json.loads(client.get("/system/tasks/t1").content) == task
