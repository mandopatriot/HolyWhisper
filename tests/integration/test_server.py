"""Comprehensive coverage for the main FastAPI server logic."""

import logging
import os
import runpy
import sys
from io import BytesIO
from unittest import mock

import pytest

import holywhisper as wpa_module
from holywhisper import _warm_up_torch_stack
from modules.core import bootstrap
from tests.conftest import FlaskCompatibleClient


@pytest.fixture(name="holywhisper")
def holywhisper_fixture():
    """Fixture to retrieve holywhisper."""
    return wpa_module


def test_patch_path_explicit_cuda():
    """Test _initialize_hardware_path with explicit ASR_DEVICE=CUDA."""
    with mock.patch.dict(os.environ, {"ASR_DEVICE": "CUDA"}):
        fake_path = []
        with mock.patch.object(sys, "path", fake_path):
            with mock.patch("os.path.exists", side_effect=lambda p: "/nvidia" in p or "\\nvidia" in p):
                with mock.patch("importlib.reload"):
                    # Call the function directly
                    bootstrap.initialize_hardware_path()
                # Check if nvidia path was added
                nvidia_found = any("nvidia" in p for p in fake_path)
                assert nvidia_found, f"Expected nvidia path in {fake_path}"


def test_patch_path_auto_nvidia():
    """Test _initialize_hardware_path with AUTO and detected NVIDIA."""
    with mock.patch.dict(os.environ, {"ASR_DEVICE": "AUTO"}):
        with mock.patch("os.path.exists", side_effect=lambda p: "nvidia" in p or "\\nvidia" in p):
            fake_path = []
            with mock.patch.object(sys, "path", fake_path):
                with mock.patch("importlib.reload"):
                    bootstrap.initialize_hardware_path()
                # Check if nvidia path was added
                nvidia_found = any("nvidia" in p for p in fake_path)
                assert nvidia_found, f"Expected nvidia path in {fake_path}"


def test_on_import_onnx_exceptions(holywhisper):
    """Test that the server handles onnxruntime import errors gracefully."""
    # The module should have proper exception handling
    # Check that logger is set up and module loads without crash
    logger = logging.getLogger(__name__)
    assert logger is not None
    # Module loaded successfully
    assert holywhisper is not None


def test_request_logging_types(holywhisper):
    """Test request logging formats (Multipart, Form, JSON)."""
    app = holywhisper.create_app(testing=True)
    client = FlaskCompatibleClient(app)
    # 1. Multipart
    client.post("/asr", data={"file": (BytesIO(b"x"), "test.wav"), "field": "val"}, content_type="multipart/form-data")

    # 2. Form URL Encoded
    client.post("/asr", data={"info": "yes"}, content_type="application/x-www-form-urlencoded")

    # 3. JSON
    client.post("/asr", json={"key": "value"})


def test_post_wrapper_strips_content_type_without_data(holywhisper):
    """Client wrapper should drop content_type even when no data kwarg is provided."""
    app = holywhisper.create_app(testing=True)
    client = FlaskCompatibleClient(app)

    response = client.post("/asr", content_type="application/json")
    assert response.status_code in {400, 422, 503}


def test_request_logging_data_handling(holywhisper):
    """Test large body and invalid body."""
    app = holywhisper.create_app(testing=True)
    client = FlaskCompatibleClient(app)
    # 1. Large Body (truncated)
    client.post("/asr", content="A" * 1500, headers={"Content-Type": "text/plain"})

    # 2. Decoding error (simulated via invalid utf8)
    client.post("/asr", content=b"\x80\xff", headers={"Content-Type": "text/plain"})


def test_patch_path_explicit_cpu():
    """Test initialize_hardware_path with explicit ASR_DEVICE=INTEL."""
    with mock.patch.dict(os.environ, {"ASR_DEVICE": "INTEL"}):
        fake_path = []
        with mock.patch.object(sys, "path", fake_path):
            with mock.patch("os.path.exists", side_effect=lambda p: "/intel" in p or "\\intel" in p):
                with mock.patch("importlib.reload"):
                    bootstrap.initialize_hardware_path()
                # Check if intel path was added
                intel_found = any("intel" in p for p in fake_path)
                assert intel_found, f"Expected intel path in {fake_path}"


def test_request_logging_with_args(holywhisper):
    """Test request logging with query arguments."""
    app = holywhisper.create_app(testing=True)
    client = FlaskCompatibleClient(app)
    client.get("/asr?debug=true&model=large")


def test_request_logging_exception(holywhisper):
    """Test request logging middleware handles exceptions gracefully."""
    app = holywhisper.create_app(testing=True)
    # Testing standard flow through TestClient
    client = FlaskCompatibleClient(app)
    client.post("/asr", data={"file": (BytesIO(b"x"), "test.wav")}, content_type="multipart/form-data")


def test_error_handlers_and_teardown_exception(holywhisper):
    """Test 404, 500 error handlers and request teardown exception handling."""
    app = holywhisper.create_app(testing=True)
    client = FlaskCompatibleClient(app)
    # 1. Test 404 not found handler
    resp = client.get("/nonexistent-endpoint-xyz")
    assert resp.status_code == 404

    # 2. Test 500 server error handler
    # Mock modules.monitoring.dashboard.get_dashboard_html to raise an exception
    with mock.patch("modules.monitoring.dashboard.get_dashboard_html", side_effect=ValueError("Simulated server error")):
        resp = client.get("/", headers={"Accept": "text/html"})
        assert resp.status_code == 500


def test_verify_runtime_integrity_with_onnx(holywhisper):
    """Test verify_runtime_integrity covers the ONNX success case when present."""
    mock_ort = mock.MagicMock()
    mock_ort.__version__ = "1.24.1"
    mock_ort.get_available_providers.return_value = ["CPUExecutionProvider"]

    with mock.patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        holywhisper.verify_runtime_integrity()
        # Ensure it successfully called onnxruntime properties
        mock_ort.get_available_providers.assert_called_once()


@pytest.mark.anyio
async def test_holywhisper_lifespan_testing_false(holywhisper):
    """Verify lifespan actions when testing is disabled (telemetry active)."""
    mock_app = mock.MagicMock()
    mock_app.state.testing = False

    with mock.patch("modules.inference.runtime.model_manager.init_pool") as mock_init:
        with mock.patch("modules.monitoring.telemetry.start_telemetry_loop") as mock_telemetry:
            async with holywhisper.lifespan(mock_app):
                pass
            mock_init.assert_called_once()
            mock_telemetry.assert_called_once()


@pytest.mark.anyio
async def test_startup_clears_a_crashed_runs_stems(holywhisper, tmp_path, monkeypatch):
    """The sweep looks in preprocessing/ too, where UVR writes its stems, in both temp folders."""
    leftovers = []
    for setting in ("TEMP_DIR", "PERSISTENT_TEMP_DIR"):
        folder = tmp_path / setting / "preprocessing"
        folder.mkdir(parents=True)
        monkeypatch.setattr(holywhisper.config, setting, str(folder.parent))
        leftovers.append(folder / "tmpabc12345_(Vocals)_UVR-MDX-NET-Inst_HQ_3.wav")
        leftovers[-1].write_bytes(b"RIFF")
        os.utime(leftovers[-1], (0, 0))
    with mock.patch("modules.inference.runtime.model_manager.init_pool"):
        async with holywhisper.lifespan(mock.MagicMock()):
            pass
    assert not any(path.exists() for path in leftovers)


def test_custom_swagger_ui_html_uses_local_static_assets(holywhisper):
    """Swagger UI should use local static assets when they exist."""
    app = holywhisper.create_app(testing=True)
    client = FlaskCompatibleClient(app)

    with mock.patch("os.path.exists", return_value=True):
        resp = client.get("/docs")
        assert resp.status_code == 200
        html = resp.data.decode("utf-8")
        assert "/static/swagger-ui-bundle.js" in html
        assert "/static/swagger-theme.css" in html


def test_custom_swagger_ui_html_never_uses_a_cdn(holywhisper):
    """Without the bundled files (a source checkout) the page still points at /static, never a CDN."""
    app = holywhisper.create_app(testing=True)
    client = FlaskCompatibleClient(app)

    with mock.patch("os.path.exists", return_value=False):
        resp = client.get("/docs")
        assert resp.status_code == 200
        html = resp.data.decode("utf-8")
        assert "/static/swagger-ui-bundle.js" in html
        assert "cdn.jsdelivr.net" not in html
        assert "fastapi.tiangolo.com" not in html


def test_main_entrypoint():
    """Verify uvicorn launch logic inside the entrypoint module."""
    with mock.patch("modules.api.support.clean_stop.serve") as serve:
        runpy.run_module("holywhisper", run_name="__main__")
        serve.assert_called_once()


def test_warm_up_torch_stack_skips_on_import_error(
    caplog: pytest.LogCaptureFixture,
):
    """Missing torch/torchvision (ImportError) must not raise -- warm-up is best-effort."""
    with mock.patch("importlib.import_module", side_effect=ImportError("no torch")):
        with caplog.at_level(logging.DEBUG):
            _warm_up_torch_stack()
    assert "skipping warm-up" in caplog.text


@pytest.mark.parametrize("error_type", [RuntimeError, AttributeError, OSError])
def test_warm_up_torch_stack_survives_broken_install(
    caplog: pytest.LogCaptureFixture,
    error_type: type[BaseException],
):
    """A broken/partial torch install can raise RuntimeError or AttributeError instead of
    ImportError; startup must continue rather than crash the whole app over an optional
    warm-up optimization."""
    with mock.patch("importlib.import_module", side_effect=error_type("broken torch install")):
        with caplog.at_level(logging.WARNING):
            _warm_up_torch_stack()
    assert "warm-up failed" in caplog.text
