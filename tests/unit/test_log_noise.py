"""Lines the log used to repeat, fill up with, or call errors when they weren't."""

import errno
import io
import logging
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import tqdm

from modules.api.support import request_utils
from modules.core import logging_setup, utils
from modules.inference.pipeline import mdx_batching, preprocessing


def test_the_audio_source_is_logged_once_when_the_task_is_there(caplog):
    """The route decides it before the task exists; only the task's own line reaches its log."""
    with caplog.at_level(logging.INFO):
        request_utils._record_audio_source_mode("Audio source: MAPPED PATH (local_path) -> /tv/a.mkv")
        request_utils.log_audio_source_mode({"audio_source_mode": utils.THREAD_CONTEXT.audio_source_mode})
    assert caplog.text.count("Audio source: MAPPED PATH (local_path) -> /tv/a.mkv") == 1


def test_audio_separators_cpu_mode_line_is_dropped():
    """It says so on every OpenVINO GPU run too: it only looks for CUDA and Apple's MPS."""
    record = logging.makeLogRecord({"msg": "No hardware acceleration could be configured, running in CPU mode"})
    assert not logging_setup.IgnoreSpecificWarnings().filter(record)
    assert logging_setup.IgnoreSpecificWarnings().filter(logging.makeLogRecord({"msg": "[System] Initializing UVR"}))


@pytest.mark.parametrize("terminal", [False, True])
def test_uvr_progress_bars_show_only_on_a_terminal(monkeypatch, terminal):
    """docker logs keep each step of a bar as text: 61% of the bytes of one evening's log."""
    stderr = io.StringIO()
    stderr.isatty = lambda: terminal
    monkeypatch.setattr(sys, "stderr", stderr)
    library = SimpleNamespace(tqdm=tqdm.tqdm)
    monkeypatch.setitem(sys.modules, "library_mdx", library)
    model = type("Model", (), {"__module__": "library_mdx"})()
    for _ in range(2):  # a reload finds it wrapped already
        mdx_batching.finish_load(model, seen_before=0, batch_size=1)
    assert list(library.tqdm(range(3))) == [0, 1, 2]
    assert bool(stderr.getvalue()) is terminal


@pytest.mark.parametrize("steps", [range(4, 0, -1), [0, 7, 14], [[0, 7], [14]]], ids=["VR and MDX", "MDXC", "MDXC in batches"])
def test_every_step_of_a_model_is_a_sign_of_life(monkeypatch, steps):
    """How audio-separator 0.48.0 loops over its bar. A model whose steps aren't heard is stopped at the limit for a hanging card."""
    library, life = SimpleNamespace(tqdm=tqdm.tqdm), mock.Mock()
    monkeypatch.setitem(sys.modules, "library_mdx", library)
    monkeypatch.setattr(utils.THREAD_CONTEXT, "uvr_progress_sink", life, raising=False)
    mdx_batching.finish_load(type("Model", (), {"__module__": "library_mdx"})(), seen_before=0, batch_size=1)
    assert list(library.tqdm(steps)) == list(steps)
    assert life.beat.call_count == len(steps)


def test_a_separation_that_moves_to_the_next_folder_logs_no_error(caplog, tmp_path):
    """Out of space in one folder and fine in the next is a warning."""
    full, roomy = mock.MagicMock(), mock.MagicMock()
    full.separate.side_effect = OSError(errno.ENOSPC, "No space", str(tmp_path / "a" / "vocal.wav"))
    roomy.separate.return_value = ["vocal.wav"]
    folders = [str(tmp_path / "a"), str(tmp_path / "b")]
    with mock.patch("modules.inference.pipeline.preprocessing._candidate_output_dirs", return_value=folders):
        assert preprocessing._separate_with_fallback(full, lambda _dir: roomy, "audio.wav")[0] == ["vocal.wav"]
    assert [record.levelname for record in caplog.records if "No space left" in record.getMessage()] == ["WARNING"]
