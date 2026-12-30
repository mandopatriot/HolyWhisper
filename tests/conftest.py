"""Shared test fixtures and global mocks for the HolyWhisper test suite."""

import argparse
import gc
import importlib
import json
import os
from typing import Any
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import modules.inference.pipeline.preprocessing as prep_module
import tests
import tests.conftest_bootstrap

# Now safe to import project modules
from modules.api.routes import asr as routes_asr
from modules.api.routes import detect as routes_detect
from modules.api.routes import system as routes_system
from modules.core import config as core_config
from modules.core import config_paths
from modules.core import utils as core_utils
from modules.inference import scheduler
from modules.inference.pipeline import openvino_resolver
from modules.inference.pipeline.vad import reset_vad_state
from modules.inference.runtime import model_manager
from modules.inference.scheduler import SchedulerState

# Apply global mocks before any first-party project imports to prevent real module loading
from tests.mock_setup import mock_torch

# The app after the global mocks: the module name sorts before tests.mock_setup, so it isn't an import line.
create_app = importlib.import_module("holywhisper").create_app

# Keep imported bootstrap alive to avoid unused import warning
_ = tests.conftest_bootstrap

# Register shared config-reload restore fixture for env-driven importlib.reload tests.
# class_progress: quiet mode shows file::TestClass once, then one dot per test.
pytest_plugins = ("tests.config_reload_helpers", "tests.class_progress")


def mock_tensor_with_shape(*shape):
    """Create a mock tensor with a specific shape attribute."""
    t = mock.MagicMock()
    t.shape = shape
    t.dtype = "float32"
    t.device = "cpu"
    return t


mock_torch.cat = lambda _t, dim=0: mock_tensor_with_shape(8, 512)
mock_torch.zeros = lambda *args, **kwargs: mock_tensor_with_shape(*args)
mock_torch.full = lambda size, _v, **kwargs: mock_tensor_with_shape(*size)


class FlaskCompatibleResponse:
    """Mock response wrapper compatible with Flask client assertions."""

    def __init__(self, response):
        self._response = response

    @property
    def status_code(self):
        """Get response status code."""
        return self._response.status_code

    @property
    def data(self):
        """Get response raw content data."""
        return self._response.content

    @property
    def content_type(self):
        """Get response content-type header."""
        return self._response.headers.get("content-type")

    @property
    def headers(self):
        """Get response headers dict."""
        return self._response.headers

    def get_json(self):
        """Get response body parsed as JSON."""
        return self._response.json()

    def json(self):
        """Get response JSON data."""
        return self._response.json()


def _is_json_content_type(content_type: str) -> bool:
    """Return whether the request content type should be treated as JSON."""
    return "application/json" in content_type


def _is_upload_field(value: Any) -> bool:
    """Return whether a field should be treated as a file upload tuple."""
    return isinstance(value, tuple) and len(value) >= 2


def _normalize_upload_field(value: tuple[Any, ...]) -> tuple[str, Any, str]:
    """Convert a Flask-style upload tuple into a test-client file payload."""
    file_obj, filename = value[0], value[1]
    mime_type = value[2] if len(value) >= 3 else "application/octet-stream"
    content = file_obj.read() if hasattr(file_obj, "read") else file_obj
    return filename, content, mime_type


def _split_form_and_files(data: dict[str, Any]) -> tuple[dict[str, tuple[str, Any, str]], dict[str, Any]]:
    """Split mixed form/file payloads into upload files and form fields."""
    files = {key: _normalize_upload_field(value) for key, value in data.items() if _is_upload_field(value)}
    form_fields = {key: value for key, value in data.items() if not _is_upload_field(value)}
    return files, form_fields


def _coerce_json_string_payload(kwargs: dict[str, Any], data: str | bytes) -> dict[str, Any]:
    """Convert a JSON string or bytes payload into kwargs['json']."""
    try:
        kwargs["json"] = json.loads(data)
        kwargs.pop("data", None)
    except (json.JSONDecodeError, UnicodeDecodeError):
        kwargs["content"] = data
        kwargs["content_type"] = kwargs.get("content_type", "application/json")
    return kwargs


def _coerce_post_json_payload(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Normalize JSON payloads carried in POST kwargs."""
    data = kwargs.get("data")
    content_type = kwargs.get("content_type", "")
    if not _is_json_content_type(content_type):
        return kwargs

    if isinstance(data, dict):
        kwargs["json"] = data
        del kwargs["data"]
        return kwargs

    if isinstance(data, (str, bytes)):
        return _coerce_json_string_payload(kwargs, data)
    return kwargs


def _coerce_post_file_payload(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Normalize upload payloads carried in POST kwargs."""
    data = kwargs.get("data")
    if not isinstance(data, dict):
        return kwargs

    files, form_fields = _split_form_and_files(data)
    if files:
        kwargs["files"] = files
        kwargs["data"] = form_fields
    return kwargs


def _rewrite_post_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Normalize POST kwargs for Flask-style tests."""
    kwargs = _coerce_post_file_payload(kwargs)
    kwargs = _coerce_post_json_payload(kwargs)
    kwargs.pop("content_type", None)
    return kwargs


class FlaskCompatibleClient:
    """Mock client wrapper compatible with Flask test assertions."""

    def __init__(self, app):
        self._client = TestClient(app, raise_server_exceptions=False)

    def get(self, *args, **kwargs):
        """Perform GET request and wrap response."""
        resp = self._client.get(*args, **kwargs)
        return FlaskCompatibleResponse(resp)

    def post(self, *args, **kwargs):
        """Perform POST request with payload rewriting and wrap response."""
        if "data" in kwargs or "content_type" in kwargs:
            kwargs = _rewrite_post_kwargs(kwargs)
        resp = self._client.post(*args, **kwargs)
        return FlaskCompatibleResponse(resp)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport():
    """Parallel runs send each report between processes as UTF-8. A captured line with a film name that isn't valid UTF-8 broke them off."""
    report = yield
    report.sections = [(name, text.encode("utf-8", "backslashreplace").decode()) for name, text in report.sections]
    return report


@pytest.fixture
def client():
    """FastAPI test client with full orchestration mocks."""
    with (
        mock.patch("modules.monitoring.dashboard.psutil", create=True) as mock_psu,
        mock.patch("modules.monitoring.dashboard.utils") as mock_utils,
    ):
        mock_psu.cpu_percent.return_value = 10.0
        mock_psu.cpu_count.return_value = 8
        mock_psu.virtual_memory.return_value = argparse.Namespace(percent=50.0, used=8 * (1024**3), total=16 * (1024**3))

        mock_utils.get_system_telemetry.return_value = {
            "cpu_percent": 10.0,
            "app_cpu_percent": 5.0,
            "memory_percent": 50.0,
            "memory_used_gb": 8.0,
            "memory_total_gb": 16.0,
            "app_memory_gb": 1.0,
        }

        app = create_app(testing=True)
        yield FlaskCompatibleClient(app)


@pytest.fixture(autouse=True)
def disable_engine_isolation():
    """Keep engines and preprocessing in-process for the default suite.

    Isolation is a deployment default, but a test that merely exercises pool or
    scheduler logic should not pay to spawn a worker -- and with mocked engines the
    spawned process would import the real engine stack only to fail. Tests that mean to
    cover the out-of-process path opt back in explicitly (see
    tests/inference/engines/test_isolated_engine.py and the init_unit isolation tests).
    """
    # Attribute patches only. A review finding asked for ASR_ISOLATE_ENGINES=0 in the
    # environment as well, so that a test calling `importlib.reload(config)` would not
    # recompute the deployment default -- but isolation is an *input* to hybrid-engine
    # resolution (config_resolution.resolve_hybrid_engines requires it), so forcing it off
    # in the environment turned HYBRID_ENGINES off in every reloading test and broke the
    # CUDA+Intel hybrid cases outright. The engines those tests reload around are mocked,
    # so the default the reload restores costs nothing; the env force does.
    with mock.patch("modules.core.config.ISOLATE_ENGINES", False):
        with mock.patch("modules.core.config.ISOLATE_PREPROCESSING", False):
            yield


@pytest.fixture(autouse=True)
def approve_pytest_temp_as_media_root(tmp_path_factory):
    """Treat pytest's base temp folder as a mounted media library.

    Many tests write a file under ``tmp_path`` and send it as ``local_path`` or ``video_file``,
    standing in for a file on a media mount. A caller's path only reaches the operator's roots,
    so the base temp folder is added to ``APPROVED_ROOTS`` here. The service's own directories
    stay refused even when they sit under it. Tests about the roots themselves set
    ``APPROVED_ROOTS`` explicitly.

    A plain save and restore, not ``monkeypatch``. Requesting ``monkeypatch`` here would set it up
    before ``reset_module_state`` and tear it down after, so a test's own patches (such as
    ``HARDWARE_UNITS``) would still be in place when that teardown rebuilds the scheduler.
    """
    saved = core_config.APPROVED_ROOTS
    core_config.APPROVED_ROOTS = [*saved, str(tmp_path_factory.getbasetemp())]
    try:
        yield
    finally:
        core_config.APPROVED_ROOTS = saved


#: The service's default model cache, relative to the working directory (the checkout in tests).
ORIGINAL_LOCAL_CACHE = config_paths.LOCAL_CACHE
# Tests that reload config with a cleared environment fall back to this default, and resolving it
# creates ./model_cache (with .state and temp) in the checkout. Point the default at the suite's
# temporary folder instead; test_ov_cache_dir_default restores it for itself.
config_paths.LOCAL_CACHE = os.path.join(tests.SUITE_STATE_DIR, "model_cache")
# The default data folder too: /app/data is ./data in the test container, and in a fresh checkout the
# first of those tests created it and failed real_log_dir_untouched. Later runs found it there.
config_paths.DEFAULT_PERSISTENT_DIR = tests.SUITE_STATE_DIR


def _real_log_dirs() -> list:
    """The folders the service would keep its logs in on this machine, from the environment before
    tests/__init__ redirected it: WHISPER_LOG_DIR, the state folder, /app/data, ./model_cache/.state.

    Listed, not resolved: resolving them (config_paths) creates the folders, which is itself a write.
    """
    env = tests.ORIGINAL_ENV
    cache = env.get("OV_CACHE_DIR") or ORIGINAL_LOCAL_CACHE
    candidates = [env.get("WHISPER_LOG_DIR"), env.get("WHISPER_STATE_DIR"), env.get("WHISPER_PERSISTENT_DIR") or "/app/data"]
    candidates.append(os.path.join(cache, ".state"))
    return sorted({os.path.abspath(path) for path in candidates if path})


#: The real log folders (on a host, /app/data or ./model_cache/.state), which no test may write.
REAL_LOG_DIRS = _real_log_dirs()


def _log_dir_snapshot() -> dict:
    """Each real log folder (present or absent) and every file and folder under it, at any depth,
    with its size and modification time."""
    snapshot = {}
    for folder in REAL_LOG_DIRS:
        if not os.path.isdir(folder):
            snapshot[folder] = "absent"
            continue
        snapshot[folder] = "present"  # so creating an empty folder counts as a change too
        for root, dirs, files in os.walk(folder):
            for name in (*dirs, *files):
                path = os.path.join(root, name)
                try:
                    stat = os.lstat(path)
                except OSError:
                    continue
                snapshot[path] = (stat.st_size, stat.st_mtime_ns)
    return snapshot


@pytest.fixture(autouse=True)
def real_log_dir_untouched():
    """Fail any test that creates, changes or removes a file in the real log directory."""
    before = _log_dir_snapshot()
    yield
    after = _log_dir_snapshot()
    changed = sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))
    assert not changed, f"this test wrote to the real log folders: {changed}"


@pytest.fixture(autouse=True)
def reset_module_state():
    """Reset module-level state between tests to prevent test pollution."""
    # Force reset module state before test
    # The request context too: a test that picks a unit leaves THREAD_CONTEXT.vad_threshold (and
    # the like) on the main thread, and vad_threshold.current() then ignored a later test's
    # patched VAD_THRESHOLD (test_speech_check, when the whole directory ran in one process). A
    # leaked task id also made get_temp_dir treat a later test as a running task (job_temp).
    core_utils.THREAD_CONTEXT.reset()
    # OpenVINO families marked unavailable at runtime: test_mark_openvino_families left NPU
    # disabled, and a later NPU-load test (test_get_npu_load_scheduler_fallback) then failed.
    openvino_resolver.clear_openvino_disabled_families()
    model_manager.MODEL_POOL = {}
    model_manager.PREPROCESSOR_POOL = {}
    prep_module.Separator = None
    prep_module.ort = None
    scheduler.STATE = SchedulerState()
    reset_vad_state()
    gc.collect()

    yield

    # Also reset after test
    core_utils.THREAD_CONTEXT.reset()
    openvino_resolver.clear_openvino_disabled_families()
    model_manager.MODEL_POOL = {}
    model_manager.PREPROCESSOR_POOL = {}
    prep_module.Separator = None
    prep_module.ort = None
    scheduler.STATE = SchedulerState()
    reset_vad_state()
    gc.collect()


@pytest.fixture
def routes_app():
    """Create test FastAPI app with mocked model_manager for API routes testing."""
    with (
        mock.patch("modules.api.routes.asr.model_manager") as mock_mm_asr,
        mock.patch("modules.api.routes.detect.model_manager") as mock_mm_det,
        mock.patch("modules.inference.pipeline.language_detection.run_voting_detection") as mock_ld,
    ):
        mock_mm_asr.is_engine_initialized.return_value = True
        mock_mm_det.is_engine_initialized.return_value = True

        mock_ld.return_value = {"confidence": 0.95, "detected_language": "en", "language": "en", "language_code": "en"}

        mock_mm_asr.run_transcription.return_value = {
            "text": "Hello world",
            "segments": [{"timestamp": (0.0, 1.0), "text": "Hello world"}],
        }

        test_app = FastAPI(title="Test App")
        test_app.include_router(routes_system.router)
        test_app.include_router(routes_asr.router)
        test_app.include_router(routes_detect.router)
        yield test_app


@pytest.fixture
def routes_client(request):
    """Create test client for routes_app."""
    app = request.getfixturevalue("routes_app")
    return FlaskCompatibleClient(app)
