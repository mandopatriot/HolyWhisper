"""Targeted branch coverage tests for routes_detect helpers."""

import asyncio
import concurrent.futures
import contextlib
import io
import json
from unittest import mock

import anyio
import pytest
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from modules.api.routes import detect as routes_detect
from modules.api.routes import detect_coalescing
from modules.core import utils
from modules.inference import scheduler
from modules.monitoring import history_manager


def test_build_request_params_excludes_real_uploaded_file_objects():
    """Regression: `await request.form()` (Starlette) yields plain
    starlette.datastructures.UploadFile instances, never the fastapi.UploadFile
    subclass -- checking `isinstance(v, fastapi.UploadFile)` always failed for real
    uploads, so the file object's raw repr (e.g. "UploadFile(filename='audio_file', ...")
    leaked into the request_json audit payload instead of being skipped."""
    real_upload = StarletteUploadFile(file=io.BytesIO(b"pcm bytes"), filename="audio_file")
    request = mock.MagicMock()
    request.query_params = {}
    form_data = {"audio_file": real_upload, "encode": "false", "video_file": "/tv/show.avi"}

    _build_request_params = routes_detect.__dict__["_build_request_params"]
    params = _build_request_params(request, form_data)

    assert "audio_file" not in params
    assert params["encode"] == "false"
    assert params["video_file"] == "/tv/show.avi"


def _shown_params(client, **request) -> dict:
    """What a request to /detect-language leaves for the dashboard and the history."""
    with (
        mock.patch.object(routes_detect.config, "ENABLE_LD_REQUEST_COALESCING", False),
        mock.patch.object(routes_detect, "_run_detection_without_dedupe", return_value={}) as run,
    ):
        assert client.post("/detect-language?encode=false&color=red", **request).status_code == 200
    return run.call_args.kwargs["worker_context"]["request_json"]


def test_only_the_fields_the_route_knows_are_kept(routes_client):
    """From the address, a form or a JSON body, each at a length that can be shown."""
    form = {"audio_file": (io.BytesIO(b"\x00\x01" * 1000), "a.raw"), "video_file": "/tv/" + "s" * 600, "note": "x"}
    assert _shown_params(routes_client, data=form) == {"encode": "false", "video_file": "/tv/" + "s" * 496}

    with mock.patch.object(routes_detect.routes_utils, "resolve_and_materialize_upload", return_value=("/tv/show.mkv", None)):
        shown = _shown_params(routes_client, json={"/tv/show.mkv": "", "raw_pcm": True, "note": "x", "HF_TOKEN": "x"})
    assert shown == {"encode": "false", "raw_pcm": "True", "local_path": "/tv/show.mkv"}


def _sample_worker_context() -> dict:
    return {
        "caller_info": {"ip": "127.0.0.1", "user_agent": "test"},
        "request_json": {"local_path": "/tmp/a.mp3"},
        "endpoint": "/detect-language",
        "input_flags": None,
    }


def test_await_shared_result_handles_wrap_future_exception():
    """Shared-result await should normalize exceptions from asyncio.wrap_future."""
    shared_future = concurrent.futures.Future()
    _await_shared_result = detect_coalescing.__dict__["_await_shared_result"]

    with (
        mock.patch("modules.api.routes.detect_coalescing.asyncio.wrap_future", side_effect=RuntimeError("future-error")),
        mock.patch("modules.api.routes.detect_coalescing.routes_utils.handle_error", return_value=("Error", 500)),
    ):
        response = asyncio.run(_await_shared_result(shared_future))

    assert response.status_code == 500
    body = json.loads(response.body)
    assert body["error"] == "Error"


def test_await_shared_result_returns_success_payload():
    """Shared-result await should return plain result payload on success."""
    shared_future = concurrent.futures.Future()
    payload = {"detected_language": "en"}
    shared_future.set_result((payload, None))

    _await_shared_result = detect_coalescing.__dict__["_await_shared_result"]
    response = asyncio.run(_await_shared_result(shared_future))
    assert response == payload


def test_detect_language_outer_exception_handler(routes_client):
    """Top-level detect-language should map unexpected exceptions via handle_error."""
    with mock.patch("modules.api.routes.detect.model_manager") as mock_mm:
        mock_mm.is_engine_initialized.return_value = True
        with (
            mock.patch("modules.api.routes.detect.routes_utils.parse_form_data", side_effect=RuntimeError("boom")),
            mock.patch("modules.api.routes.detect.routes_utils.handle_error", return_value=("mapped", 500)),
        ):
            response = routes_client.post("/detect-language")

    assert response.status_code == 500
    body = json.loads(response.data)
    assert body["error"] == "mapped"


def test_await_shared_result_with_dashboard_task_handles_future_exception():
    """Async coalesced follower path should map leader future exceptions."""
    shared_future = concurrent.futures.Future()
    shared_future.set_exception(RuntimeError("leader-failed"))
    _await_follower = detect_coalescing.__dict__["_await_shared_result_with_dashboard_task"]

    with (
        mock.patch("modules.api.routes.detect_coalescing.model_manager.early_task_registration", return_value=contextlib.nullcontext()),
        mock.patch("modules.api.routes.detect_coalescing.routes_utils.handle_error", return_value=("Error", 500)),
    ):
        response = asyncio.run(_await_follower(shared_future, "local_path::/tmp/a.mp3", "a.mp3", worker_context=_sample_worker_context()))

    assert response.status_code == 500
    body = json.loads(response.body)
    assert body["error"] == "Error"


def test_await_shared_result_with_dashboard_task_handles_error_tuple():
    """Async coalesced follower path should return err tuple payloads."""
    shared_future = concurrent.futures.Future()
    shared_future.set_result((None, ("boom", 500)))
    _await_follower = detect_coalescing.__dict__["_await_shared_result_with_dashboard_task"]

    with mock.patch("modules.api.routes.detect_coalescing.model_manager.early_task_registration", return_value=contextlib.nullcontext()):
        response = asyncio.run(_await_follower(shared_future, "local_path::/tmp/a.mp3", "a.mp3", worker_context=_sample_worker_context()))

    assert response.status_code == 500
    body = json.loads(response.body)
    assert body["error"] == "boom"


def test_await_shared_result_with_dashboard_task_marks_failed_for_json_error():
    """Async coalesced follower path should record JSON error metadata."""
    shared_future = concurrent.futures.Future()
    shared_future.set_result((JSONResponse(content={"error": "bad"}, status_code=500), None))
    _await_follower = detect_coalescing.__dict__["_await_shared_result_with_dashboard_task"]

    with (
        mock.patch("modules.api.routes.detect_coalescing.model_manager.early_task_registration", return_value=contextlib.nullcontext()),
        mock.patch("modules.api.routes.detect_coalescing.model_manager.record_task_failure") as mock_record,
    ):
        response = asyncio.run(_await_follower(shared_future, "local_path::/tmp/a.mp3", "a.mp3", worker_context=_sample_worker_context()))

    assert response.status_code == 500
    mock_record.assert_called_once_with("bad", 500, context="LD")


def test_log_detection_result_handles_invalid_candidate_list():
    """Logging helper should tolerate malformed list candidates without raising."""
    _log_detection_result = routes_detect.__dict__["_log_detection_result"]
    result = {
        "detected_language": "en",
        "confidence": 0.95,
        "voting_details": [("en", 0.95), ("bad",)],
        "segments_processed": 1,
        "performance": {},
    }

    with mock.patch("modules.api.routes.detect.logger.info"):
        _log_detection_result(result, 0.0)


def test_a_cancelled_wait_leaves_the_list_and_disturbs_nobody():
    """Two requests wait for a third one's detection and one is cancelled. The other gets the answer, and no entry stays "queued"."""
    follow = detect_coalescing.__dict__["_await_shared_result_with_dashboard_task"]
    shared, saved = concurrent.futures.Future(), []
    context = {"request_json": {}, "caller_info": {}, "endpoint": "/detect-language"}

    async def _wait(name):
        utils.THREAD_CONTEXT.reset()  # as the route does for each request
        return await follow(shared, "film", name, worker_context=context)

    async def _two_wait():
        waits = [asyncio.ensure_future(_wait(name)) for name in ("a.mkv", "b.mkv")]
        while len(scheduler.STATE.task_registry) < 2 or any(t["status"] != "queued" for t in scheduler.STATE.task_registry.values()):
            await asyncio.sleep(0.01)
        waits[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waits[0]
        left = [task["filename"] for task in scheduler.STATE.task_registry.values()]
        shared.set_result(({"language": "en"}, None))
        return left, await waits[1]

    with mock.patch.object(history_manager, "log_completed_task", side_effect=saved.append):
        left, answer = asyncio.run(asyncio.wait_for(_two_wait(), 20))
    assert (left, answer) == (["b.mkv"], {"language": "en"}) and not scheduler.STATE.task_registry
    assert [(job["filename"], job["status"]) for job in saved] == [("a.mkv", "cancelled"), ("b.mkv", "completed")]


@pytest.mark.parametrize(("ends", "status"), [("fails", "failed"), ("is cancelled", "cancelled")])
def test_a_wait_that_ends_while_it_is_registered_leaves_the_list(ends, status):
    """The entry is there already, and the step after it fails, or the request goes."""
    follow, saved = detect_coalescing.__dict__["_await_shared_result_with_dashboard_task"], []
    context = {"request_json": {}, "caller_info": {}, "endpoint": "/detect-language"}

    async def _wait():
        utils.THREAD_CONTEXT.reset()
        with anyio.CancelScope() as scope:

            def _at_the_end(_context):
                if ends == "fails":
                    raise RuntimeError("no room")
                anyio.from_thread.run_sync(scope.cancel)

            with mock.patch.object(detect_coalescing.routes_utils, "log_audio_source_mode", _at_the_end), contextlib.suppress(RuntimeError):
                await follow(concurrent.futures.Future(), "film", "a.mkv", worker_context=context)

    with mock.patch.object(history_manager, "log_completed_task", side_effect=saved.append):
        asyncio.run(asyncio.wait_for(_wait(), 20))
    assert [job["status"] for job in saved] == [status] and not scheduler.STATE.task_registry
