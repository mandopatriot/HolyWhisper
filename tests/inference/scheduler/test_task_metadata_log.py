"""A metadata update with no registry entry logs the field names, never their values."""

import logging
import threading
from types import SimpleNamespace

from modules.core import utils
from modules.inference.scheduler import task_helpers


def test_missing_entry_logs_field_names_only(caplog):
    """filename, source_path and live_text can name a file or quote a transcript, so the WARNING names fields only."""
    utils.THREAD_CONTEXT.reset()
    state = SimpleNamespace(task_registry={}, task_registry_lock=threading.Lock())
    with caplog.at_level(logging.WARNING, logger=task_helpers.__name__):
        task_helpers.update_task_metadata(state, filename="private-interview.wav", source_path="/media/x/y.mkv", live_text="secret words")
    assert "Skipping metadata update of: filename, live_text, source_path" in caplog.text
    for value in ("private-interview.wav", "/media/x/y.mkv", "secret words"):
        assert value not in caplog.text
