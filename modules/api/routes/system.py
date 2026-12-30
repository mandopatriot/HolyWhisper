"""
System and Diagnostic Routes for HolyWhisper
"""

import logging
import os
from typing import Optional

import anyio
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

from modules.api.support import request_utils as routes_utils
from modules.api.support import security, status_view
from modules.api.support.readable_json import ReadableJSONResponse
from modules.core import config, config_metrics, config_nemo, engine_registry, logging_setup, model_provisioning, source_offer, utils
from modules.inference import scheduler
from modules.monitoring import dashboard, history_manager, prometheus, telemetry, telemetry_manager

router = APIRouter(tags=["System"])
logger = logging.getLogger(__name__)

_START_ONLY_SETTINGS = frozenset({"ASR_MODEL", "ASR_DEVICE"})
_START_ONLY_ERROR = (
    "ASR_MODEL and ASR_DEVICE can't be changed while the server runs. Set them in the container's environment and restart it."
)


def _parse_int_setting(env_key: str, fallback: int, minimum: int, maximum: int) -> int:
    """Parse a bounded integer setting from the environment."""
    raw = os.environ.get(env_key, "")
    if not raw:
        return fallback
    try:
        value = int(raw)
    except ValueError:
        return fallback
    return value if minimum <= value <= maximum else fallback


def _telemetry_retention_hours_setting() -> int:
    """Return bounded TELEMETRY_RETENTION_HOURS from the environment."""
    return _parse_int_setting("TELEMETRY_RETENTION_HOURS", config.TELEMETRY_RETENTION_HOURS, 1, 720)


def _log_retention_days_setting() -> int:
    """Return bounded LOG_RETENTION_DAYS from the environment."""
    return _parse_int_setting("LOG_RETENTION_DAYS", config.LOG_RETENTION_DAYS, 1, 90)


@router.get("/")
def root(request: Request):
    """
    Service Health Check / Dashboard
    ---
    Returns JSON health status or HTML dashboard depending on Accept header.
    """
    if "text/html" in request.headers.get("accept", ""):
        return HTMLResponse(content=dashboard.get_dashboard_html())

    logger.info("[System] Health check (JSON): OK")
    return {
        "message": "Whisper ASR Webservice is working",
        "status": "healthy",
        "app": config.APP_NAME,
        "version": config.VERSION,
        "build": config.IMAGE_BUILD,
        "source": source_offer.SOURCE_LINK,
        "licence": source_offer.LICENCE,
        "dashboard": f"{request.base_url}dashboard",
    }


@router.get("/health")
async def health() -> JSONResponse:
    """
    Health Check
    ---
    200 while the server takes jobs, 503 when a speech model couldn't be downloaded. Needs no key, so it says nothing else.
    """
    # async: a plain def waits for one of the 40 threads that waiting transcriptions hold.
    if model_provisioning.gave_up():
        return JSONResponse(content={"status": "models_unavailable"}, status_code=503)
    return JSONResponse(content={"status": "ok"})


@router.get("/status", response_class=ReadableJSONResponse)
@router.get("/system/stats", response_class=ReadableJSONResponse)
def status():
    """
    Hardware and Model Diagnostics
    ---
    Returns CPU, Memory, GPU/NPU utilization and active session counts.
    """
    stats = dashboard.get_status_data()
    _normalize_status_aliases(stats)
    _update_engine_metadata(stats)
    status_view.keep_public_fields(stats)

    logger.debug("[System] Status check: %d active, %d queued", stats.get("active_sessions", 0), stats.get("queued_sessions", 0))
    return stats


@router.get("/metrics")
def metrics():
    """
    Prometheus Metrics
    ---
    Queue, job and unit counters in Prometheus's text format. 404 unless METRICS_ENABLED is on.
    """
    if not config_metrics.METRICS_ENABLED:
        raise HTTPException(status_code=404)
    return Response(content=prometheus.render(telemetry.get_minimal_stats()), media_type=prometheus.CONTENT_TYPE)


def _normalize_status_aliases(stats: dict):
    has_system = "system" in stats
    has_telemetry = "telemetry" in stats
    if has_system == has_telemetry:
        _ensure_default_status_maps(stats, has_system)
        return
    _mirror_missing_status_alias(stats, has_system)


def _mirror_missing_status_alias(stats: dict, has_system: bool):
    if has_system:
        stats["telemetry"] = stats["system"]
    else:
        stats["system"] = stats["telemetry"]


def _ensure_default_status_maps(stats: dict, has_system: bool):
    if not has_system:
        stats["telemetry"] = {}
        stats["system"] = {}


def _update_engine_metadata(stats: dict):
    if "engines" not in stats or not isinstance(stats.get("engines"), dict):
        stats["engines"] = {}

    resolution = getattr(config, "ASR_ENGINE_RESOLUTION", None)
    if resolution is None:
        resolution = getattr(config, "asr_engine_resolution", f"explicit -> {config.ASR_ENGINE}")

    engine_meta = {
        "selected": config.ASR_ENGINE,
        "source": getattr(config, "ASR_ENGINE_SOURCE", "explicit"),
        "resolution": resolution,
        "supported": engine_registry.supported_engines(),
    }
    stats["engines"].update(engine_meta)
    stats["asr_engine"] = engine_meta["selected"]
    stats["supported_asr_engines"] = engine_meta["supported"]
    _add_nemo_metadata(stats["engines"])


def _add_nemo_metadata(engines: dict):
    """Which NeMo model and quantization run, when the engine is one of them.

    Reported because the engine name alone does not say: PARAKEET may be v3 or the English
    v2, and a benchmark report that records only the engine cannot be reproduced.
    """
    if not engine_registry.is_nemo_engine(config.ASR_ENGINE):
        return
    spec = config_nemo.model_spec(config.ASR_ENGINE)
    engines["nemo"] = {
        "model": spec.name,
        "revision": spec.revision,
        "quantization": config_nemo.NEMO_QUANTIZATION,
        "companion_device": config_nemo.NEMO_COMPANION_DEVICE,
        "languages": sorted(spec.languages),
    }


@router.get("/history", response_class=ReadableJSONResponse)
@router.get("/system/history", response_class=ReadableJSONResponse)
def get_history(request: Request):
    """
    Retrieve full task history
    ---
    Get the list of recently completed and active tasks: transcripts, logs and caller details
    included, so it needs the admin key when ADMIN_API_KEY is set, otherwise API_KEY when set.
    """
    auth_err = security.verify_admin_request(request)
    if auth_err:
        return JSONResponse(content={"error": auth_err[0]}, status_code=auth_err[1])
    return history_manager.get_history()


@router.get("/system/tasks/{task_id}", response_class=ReadableJSONResponse)
def get_task_detail(request: Request, task_id: str):
    """
    One active task's live text and logs
    ---
    The dashboard's live panel reads these here, since /status leaves them out.
    """
    auth_err = security.verify_admin_request(request)
    if auth_err:
        return JSONResponse(content={"error": auth_err[0]}, status_code=auth_err[1])
    detail = telemetry.get_task_detail(task_id)
    if detail is None:
        return JSONResponse(content={"error": "No active task with that id"}, status_code=404)
    return detail


@router.post("/system/history/clear", responses={500: {"description": "Failed to clear the history"}})
def clear_history(request: Request):
    """
    Purge all task history
    ---
    Clear all task records from the history manager.
    """
    auth_err = security.verify_admin_request(request)
    if auth_err:
        return JSONResponse(content={"error": auth_err[0]}, status_code=auth_err[1])

    security.audit_log_admin_action(request, "clear_history")
    try:
        history_manager.clear_history()
    except OSError as e:
        logger.exception("[System] Failed to clear the history: %s", e)
        raise HTTPException(status_code=500, detail="Failed to clear the history") from e
    return {"status": "success", "message": "History cleared"}


@router.post("/system/telemetry/clear", responses={500: {"description": "Failed to clear telemetry"}})
def clear_telemetry(request: Request):
    """
    Purge all telemetry history
    ---
    Clear all telemetry snapshots from the database.
    """
    auth_err = security.verify_admin_request(request)
    if auth_err:
        return JSONResponse(content={"error": auth_err[0]}, status_code=auth_err[1])

    try:
        security.audit_log_admin_action(request, "clear_telemetry")
        telemetry_manager.clear_telemetry_history()
        telemetry.clear_telemetry()
        return {"status": "success", "message": "Telemetry cleared"}
    except OSError as e:
        logger.exception("[System] Failed to clear telemetry history: %s", e)
        raise HTTPException(status_code=500, detail="Failed to clear telemetry") from e


@router.post("/system/cleanup")
def trigger_cleanup(request: Request):
    """
    Manually trigger temporary asset cleanup
    ---
    Force removal of old temporary audio files.
    """
    auth_err = security.verify_admin_request(request)
    if auth_err:
        return JSONResponse(content={"error": auth_err[0]}, status_code=auth_err[1])

    security.audit_log_admin_action(request, "trigger_cleanup")
    utils.purge_temporary_assets(max(scheduler.longest_job_sec(), utils.oldest_upload_sec()))
    utils.cleanup_old_logs(config.LOG_DIR, days=_log_retention_days_setting())
    return {"status": "success", "message": "Cleanup triggered"}


@router.get("/dashboard")
def render_dashboard():
    """
    Direct Dashboard Access
    ---
    View the HTML monitoring dashboard.
    """
    return HTMLResponse(content=dashboard.get_dashboard_html())


@router.get("/logs/download")
def download_logs(request: Request):
    """
    System Log Export
    ---
    Download the system log file.
    """
    auth_err = security.verify_admin_request(request)
    if auth_err:
        return JSONResponse(content={"error": auth_err[0]}, status_code=auth_err[1])

    log_name = "whisper_pro.log"
    log_path = _resolve_log_path(log_name)

    if not log_path:
        return JSONResponse(content={"error": "Log file not found"}, status_code=404)

    _flush_log_handlers()

    try:
        security.audit_log_admin_action(request, "download_logs")
        with open(log_path, "rb") as f:
            content = f.read()
        headers = {
            "Content-Disposition": f'attachment; filename="{log_name}"',
            "Cache-Control": "no-cache, no-store, must-revalidate, post-check=0, pre-check=0",
            "Pragma": "no-cache",
            "Expires": "0",
        }
        return Response(content=content, media_type="text/plain", headers=headers)
    except (RuntimeError, OSError, ValueError, KeyError, AttributeError, TypeError) as e:
        msg, code = routes_utils.generic_error(e, "System", 404 if isinstance(e, FileNotFoundError) else 500)
        return JSONResponse(content={"error": msg}, status_code=code)


def _resolve_log_path(log_name: str) -> Optional[str]:
    path = os.path.join(config.LOG_DIR, log_name)
    if os.path.exists(path):
        return path
    path = os.path.join(config.TEMP_DIR, log_name)
    if os.path.exists(path):
        return path
    logger.error("[System] Log download failed: File not found at %s", path)
    return None


def _flush_log_handlers():
    try:
        for handler in logging.root.handlers:
            handler.flush()
    except (RuntimeError, OSError, ValueError, KeyError, AttributeError, TypeError) as e:
        logger.debug("[System] Minor error during log flush: %s", e)


@router.get("/settings")
@router.get("/system/settings")
def get_settings(request: Request):
    """View current service settings (admin-protected)."""
    auth_err = security.verify_admin_request(request)
    if auth_err:
        return JSONResponse(content={"error": auth_err[0]}, status_code=auth_err[1])
    return {
        "ASR_MODEL": config.ASR_MODEL,
        "ASR_DEVICE": config.ASR_DEVICE,
        "ASR_ENGINE": config.ASR_ENGINE,
        "TELEMETRY_RETENTION_HOURS": _telemetry_retention_hours_setting(),
        "LOG_RETENTION_DAYS": _log_retention_days_setting(),
    }


@router.post("/settings")
@router.post("/system/settings")
async def update_settings(request: Request):
    """
    Dynamic Service Configuration
    ---
    Change how long telemetry and logs are kept. The model and the device are fixed at start.
    """
    auth_err = security.verify_admin_request(request)
    if auth_err:
        return JSONResponse(content={"error": auth_err[0]}, status_code=auth_err[1])

    try:
        return await _update_settings_impl(request)
    except (RuntimeError, OSError, ValueError, KeyError, AttributeError, TypeError) as e:
        msg, code = routes_utils.generic_error(e, "System", 404 if isinstance(e, FileNotFoundError) else 500)
        return JSONResponse(content={"error": msg}, status_code=code)


async def _update_settings_impl(request: Request):
    data, early_err = await _parse_and_validate_settings_payload(request)
    if early_err:
        return early_err
    security.audit_log_admin_action(request, "update_settings", f"keys={list(data.keys())}")
    await anyio.to_thread.run_sync(_apply_settings_updates, data)
    return {"status": "success", "message": "Settings updated"}


async def _parse_and_validate_settings_payload(request: Request) -> tuple[dict, Optional[JSONResponse]]:
    data, parse_err = await _parse_settings_payload(request)
    if parse_err:
        return {}, parse_err
    empty_err = _validate_non_empty_settings_payload(data)
    if empty_err:
        return {}, empty_err
    validation_err = _validate_settings_data(data)
    if validation_err:
        return {}, validation_err
    return data, None


async def _parse_settings_payload(request: Request) -> tuple[dict, Optional[JSONResponse]]:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return {}, JSONResponse(content={"error": "Malformed JSON"}, status_code=400)
        return payload, None
    except ValueError:
        # json.JSONDecodeError is a ValueError subclass, so this covers malformed JSON too.
        return {}, JSONResponse(content={"error": "Malformed JSON"}, status_code=400)


def _validate_non_empty_settings_payload(data: dict) -> Optional[JSONResponse]:
    if data:
        return None
    return JSONResponse(content={"error": "No data provided"}, status_code=400)


def _refuse_start_only_settings(data: dict) -> Optional[JSONResponse]:
    """Refuse the whole request when it names the model or the device: the server reads both once, at its start."""
    if _START_ONLY_SETTINGS.isdisjoint(data):
        return None
    return JSONResponse(content={"error": _START_ONLY_ERROR}, status_code=400)


def _validate_retention_ranges(data: dict) -> Optional[JSONResponse]:
    if _is_invalid_positive_int_setting(data, "telemetry_retention_hours", min_val=1, max_val=720):
        return JSONResponse(
            content={"error": "telemetry_retention_hours must be an integer between 1 and 720"},
            status_code=400,
        )
    if _is_invalid_positive_int_setting(data, "log_retention_days", min_val=1, max_val=90):
        return JSONResponse(
            content={"error": "log_retention_days must be an integer between 1 and 90"},
            status_code=400,
        )
    return None


def _validate_settings_data(data: dict) -> Optional[JSONResponse]:
    start_only_err = _refuse_start_only_settings(data)
    if start_only_err:
        return start_only_err
    return _validate_retention_ranges(data)


def _is_invalid_positive_int_setting(data: dict, key: str, min_val: int = 1, max_val: int = 1000) -> bool:
    if key not in data:
        return False
    raw_value = data[key]
    if isinstance(raw_value, (bool, float)):
        return True
    try:
        val = int(raw_value)
        return val < min_val or val > max_val
    except (ValueError, TypeError):
        return True


def _apply_settings_updates(data: dict) -> None:
    _update_telemetry_retention_setting(data)
    _update_log_retention_setting(data)


def _update_telemetry_retention_setting(data: dict):
    if "telemetry_retention_hours" in data:
        val = int(data["telemetry_retention_hours"])
        config.update_env("TELEMETRY_RETENTION_HOURS", val)
        config.TELEMETRY_RETENTION_HOURS = val
        logger.info("[Settings] Telemetry retention updated to %sh", val)


def _update_log_retention_setting(data: dict):
    if "log_retention_days" in data:
        val = int(data["log_retention_days"])
        config.update_env("LOG_RETENTION_DAYS", val)
        logger.info("[Settings] Log retention updated to %sd", val)
        logging_setup.update_log_retention(val)


@router.get("/analytics")
@router.get("/system/analytics")
def get_analytics(request: Request):
    """
    Retrieve service usage analytics
    ---
    Get cumulative and daily breakdown of tasks and durations.
    """
    if "text/html" in request.headers.get("accept", ""):
        return HTMLResponse(content=dashboard.get_analytics_html())

    data = history_manager.get_analytics_data()
    return data


@router.get("/help")
def help_endpoint(request: Request):
    """
    API Discovery
    """
    off = set() if config_metrics.METRICS_ENABLED else {"/metrics"}
    return {
        "app": config.APP_NAME,
        "version": config.VERSION,
        "endpoints": sorted((security.API_KEY_PROTECTED_PATHS - off) | {"/dashboard", "/logs/download", "/settings"}),
        "docs": f"{request.base_url}docs",
    }
