"""Branch coverage tests for modules/core/logging_setup.py."""

import logging
import os
from unittest import mock

import pytest

from modules.core import logging_setup


def test_contextual_filter_includes_step_info_when_present(monkeypatch):
    """Contextual filter should include step info in task context when present."""
    filt = logging_setup.ContextualFilter()
    record = logging.LogRecord("test", logging.INFO, "p", 1, "msg", (), None)

    logging_setup.utils.THREAD_CONTEXT.reset()
    # raising=False: after reset() neither attribute exists yet; monkeypatch deletes both again
    # on teardown instead of leaving this test's task context behind.
    monkeypatch.setattr(logging_setup.utils.THREAD_CONTEXT, "filename", "file.wav", raising=False)
    monkeypatch.setattr(logging_setup.utils.THREAD_CONTEXT, "step_info", "(1/3)", raising=False)

    assert filt.filter(record) is True
    assert getattr(record, "task_ctx", "") == "[file.wav] (1/3)"
    assert repr(filt) == "ContextualFilter()"


def test_a_record_takes_one_line_whatever_its_values_hold():
    """Line breaks and terminal codes in a value are written out, and a traceback is indented below its record."""
    formatter = logging_setup.OneLineFormatter("%(levelname)s %(message)s")
    with pytest.raises(ValueError) as caught:
        raise ValueError("no such file: a\nINFO b")
    trace = (caught.type, caught.value, caught.tb)
    record = logging.LogRecord("x", logging.ERROR, "p", 1, "Not found: %s", ("a\r\nINFO b\x1b[31m\u2028c\td",), trace)

    first, *rest = formatter.format(record).split("\n")

    assert first == "ERROR Not found: a\\r\\nINFO b\\x1b[31m\\u2028c\td"
    assert "  INFO b" in rest
    assert all(line.startswith("  ") for line in rest)


def test_every_log_output_keeps_a_record_on_one_line():
    """The console, the log file and the dashboard's task logs."""
    logging_setup.setup_logging()
    ours = [h for h in logging.root.handlers if type(h).__module__.startswith(("modules.", "logging"))]
    assert len(ours) >= 3
    assert all(isinstance(handler.formatter, logging_setup.OneLineFormatter) for handler in ours)


def test_log_buffer_handler_emit_swallows_format_errors():
    """Log buffer handler should tolerate formatting/runtime issues without raising."""
    handler = logging_setup.LogBufferHandler()
    record = logging.LogRecord("x", logging.INFO, "p", 1, "x", (), None)

    with mock.patch.object(handler, "format", side_effect=ValueError("boom")):
        handler.emit(record)


def test_resolve_log_buffer_target_key_prefers_task_then_thread(monkeypatch):
    """Log buffer routing should prefer task keys and then fallback to thread keys."""
    resolver = getattr(logging_setup, "_resolve_log_buffer_target_key")
    # A dict of the test's own, so the shared TASK_LOGS is left as it was.
    monkeypatch.setattr(logging_setup, "TASK_LOGS", {"task-1": [], 99: []})
    with logging_setup.TASK_LOGS_LOCK:
        assert resolver("task-1", 99) == "task-1"
        assert resolver(None, 99) == 99
        assert resolver("missing", 7) is None


def test_get_file_handler_returns_none_on_initialization_error():
    """File handler factory should return None when filesystem setup fails."""
    holder = getattr(logging_setup, "_FILE_HANDLER_HOLDER")
    holder[0] = None
    with (
        mock.patch("modules.core.logging_setup.os.makedirs", side_effect=OSError("nope")),
        mock.patch("builtins.print") as mock_print,
    ):
        assert logging_setup.get_file_handler() is None
    mock_print.assert_called_once()


def test_a_retention_that_is_not_a_number_keeps_the_log_file(tmp_path):
    """The handler takes config's checked value. Reading the environment again left the service without a log file."""
    with (
        mock.patch.dict(os.environ, {"LOG_RETENTION_DAYS": "abc"}),
        mock.patch("modules.core.logging_setup._FILE_HANDLER_HOLDER", [None]),
        mock.patch.object(logging_setup.config, "LOG_DIR", str(tmp_path)),
    ):
        handler = logging_setup.get_file_handler()
    assert handler is not None
    handler.close()
    assert handler.backupCount == logging_setup.config.LOG_RETENTION_DAYS


def test_update_log_retention_logs_error_on_invalid_value():
    """Dynamic retention update should log errors for invalid values."""
    fake_handler = mock.MagicMock()
    with (
        mock.patch("modules.core.logging_setup.get_file_handler", return_value=fake_handler),
        mock.patch("modules.core.logging_setup.logger") as mock_logger,
    ):
        logging_setup.update_log_retention("not-an-int")
        mock_logger.exception.assert_called_once()


def test_openvino_device_and_probe_lines_error_paths():
    """OpenVINO diagnostics line builders should handle import and property errors."""
    get_openvino_devices_line = getattr(logging_setup, "_get_openvino_available_devices_line")
    get_openvino_probe_lines = getattr(logging_setup, "_get_openvino_target_probe_lines")

    with mock.patch("modules.core.logging_setup.importlib.import_module", side_effect=ImportError("missing")):
        line = get_openvino_devices_line()
        assert "unavailable" in line

    ov_module = mock.MagicMock()
    ov_core = mock.MagicMock()
    ov_core.get_property.side_effect = RuntimeError("bad-target")
    ov_module.Core.return_value = ov_core

    with (
        mock.patch.dict("os.environ", {"INTEL_DEEP_OV_PROBE": "1"}, clear=False),
        mock.patch("modules.core.logging_setup.importlib.import_module", return_value=ov_module),
    ):
        lines = get_openvino_probe_lines()
        assert lines
        assert "[OPENVINO TARGET PROBE]" in lines[0]
        assert any("unavailable" in line for line in lines[1:])


def test_log_banner_config_lines_without_optional_sections():
    """Banner rendering should skip optional sections cleanly when absent."""
    banner_config_lines = getattr(logging_setup, "_banner_config_lines")
    cfg = {
        "threads": "ASR=1 | Preprocess=1 | FFmpeg=1",
        "asr_display": "CPU",
        "prep_display": "CPU",
        "resource_pool": "CPU",
        "unique_props": [],
        "intel": [],
        "model_status": "OK",
        "cache_status": "OK",
    }
    lines = banner_config_lines(cfg)
    assert "  [DEVICE PROPERTIES]" not in lines
    assert not any("Binary Cache Status" in line for line in lines)


@pytest.mark.parametrize(
    ("edition", "shown"), [("cpu", False), ("nvidia", False), ("intel", True), ("nvidia-intel", True), ("full", True), ("", True)]
)
def test_the_intel_block_is_only_on_images_with_intel_support(monkeypatch, edition, shown):
    """On the nvidia image it listed Intel settings and "OpenVINO devices: CPU". An unknown image keeps the block."""
    monkeypatch.setattr(logging_setup.config, "IMAGE_EDITION", edition)
    monkeypatch.setattr(logging_setup, "_get_openvino_available_devices_line", lambda: "  OpenVINO devices: GPU")
    monkeypatch.setattr(logging_setup, "_get_openvino_target_probe_lines", lambda: [])
    text = "\n".join(logging_setup._banner_config_lines(logging_setup._build_banner_config()))
    assert all((part in text) == shown for part in ("[INTEL RUNTIME ENV]", "OpenVINO devices", "Binary Cache Status"))
    assert "Model Source" in text
