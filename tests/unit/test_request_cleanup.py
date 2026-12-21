"""The middleware's fallback cleanup runs off the event loop, and always resets the registry and logs."""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.api.support import request_utils
from modules.core import utils


def _request(files):
    return SimpleNamespace(state=SimpleNamespace(tracked_files=files))


@pytest.mark.anyio
async def test_fallback_cleanup_runs_on_a_worker_thread_then_resets_and_logs():
    """The removes run off the event loop's thread, and the registry reset and the log follow."""
    loop_thread = threading.get_ident()
    seen = {}

    def _cleanup(request):
        seen["thread"], seen["request"] = threading.get_ident(), request

    before = utils.REQUEST_TRACKED_FILES_VAR.get()
    token = utils.REQUEST_TRACKED_FILES_VAR.set(["a.wav"])
    logged = mock.Mock()
    request = _request(["a.wav"])
    with mock.patch.object(utils, "cleanup_tracked_files", side_effect=_cleanup):
        await request_utils.finish_request_cleanup(request, token, logged)
    assert seen["thread"] != loop_thread
    assert seen["request"] is request
    assert utils.REQUEST_TRACKED_FILES_VAR.get() is before
    logged.assert_called_once_with()


@pytest.mark.anyio
async def test_a_failing_cleanup_still_resets_the_registry_and_logs():
    """A remove that raises still leaves the registry reset and the request logged."""
    before = utils.REQUEST_TRACKED_FILES_VAR.get()
    token = utils.REQUEST_TRACKED_FILES_VAR.set(["a.wav"])
    logged = mock.Mock()
    with (
        mock.patch.object(utils, "cleanup_tracked_files", side_effect=OSError("stalled mount")),
        pytest.raises(OSError),
    ):
        await request_utils.finish_request_cleanup(_request([]), token, logged)
    assert utils.REQUEST_TRACKED_FILES_VAR.get() is before
    logged.assert_called_once_with()
