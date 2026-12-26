"""
Security and Access Control Utilities for HolyWhisper
"""

import logging
import os
import secrets
from typing import Optional

from fastapi import Request
from fastapi.responses import JSONResponse

from modules.api.support import request_utils, web_pages
from modules.core import config_paths

logger = logging.getLogger(__name__)


def _is_wildcard_cors_enabled() -> bool:
    """CORS_ALLOW_ALL, or a ``*`` anywhere in CORS_ORIGINS: Starlette opens CORS to everyone for one among other entries too."""
    allow_all = config_paths.bool_env("CORS_ALLOW_ALL", False)
    return allow_all or "*" in _listed_cors_origins()


def _listed_cors_origins() -> list[str]:
    cors_env = os.environ.get("CORS_ORIGINS", os.environ.get("CORS_ALLOWED_ORIGINS", ""))
    return [origin.strip() for origin in cors_env.split(",") if origin.strip()]


def get_cors_origins() -> list[str]:
    """
    Resolve configured CORS origins from environment variables.
    Defaults to empty list (disabling wildcard cross-origin access) unless explicitly configured.
    """
    if _is_wildcard_cors_enabled():
        logger.warning("[Security] CORS wildcard (*) is enabled. Sensitive endpoints may be accessible cross-origin.")
        return ["*"]

    origins = _listed_cors_origins()
    if origins:
        logger.info("[Security] CORS allowed origins configured: %s", origins)
    return origins


def get_api_key() -> str:
    """Retrieve global API key from environment.

    An empty ``API_KEY`` counts as unset, so ``WHISPER_API_KEY`` still applies: compose
    forwards ``API_KEY=${API_KEY:-}``, which would otherwise hide the alias and leave a
    deployment that uses it unauthenticated.
    """
    return (os.environ.get("API_KEY", "").strip() or os.environ.get("WHISPER_API_KEY", "")).strip()


def get_admin_api_key() -> str:
    """Retrieve the explicitly configured admin API key (no API_KEY fallback)."""
    return os.environ.get("ADMIN_API_KEY", "").strip()


def _header_text(request: Request, name: str) -> str:
    """A header's stripped text, read as UTF-8 when its bytes are that and as Latin-1 otherwise.

    Starlette reads every header as Latin-1, so a key sent as UTF-8 arrives garbled, and stripping it
    first could cut its last byte (0xA0 and 0x85 are spaces in Latin-1).
    """
    value = request.headers.get(name, "")
    try:
        return value.encode("latin-1").decode("utf-8").strip()
    except UnicodeError:
        return value.strip()


def extract_auth_token(request: Request) -> str:
    """Extract auth token from X-API-Key or Authorization Bearer header."""
    header_key = _header_text(request, "X-API-Key")
    if header_key:
        return header_key

    auth_header = _header_text(request, "Authorization")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()

    return ""


def verify_auth_token(provided_key: str, expected_key: str) -> bool:
    """Constant-time token verification to mitigate timing attacks."""
    if not expected_key:
        return True
    if not provided_key:
        return False
    # As bytes: compare_digest raises TypeError on non-ASCII text. surrogateescape: an environment
    # value that isn't valid UTF-8 carries surrogates, which a plain encode refuses.
    return secrets.compare_digest(provided_key.encode("utf-8", "surrogateescape"), expected_key.encode("utf-8", "surrogateescape"))


def verify_api_request(request: Request) -> Optional[tuple[str, int]]:
    """
    Verify API request against API_KEY if configured.
    Returns None if authorized, or (error_message, status_code) on failure.
    """
    expected_key = get_api_key()
    if not expected_key:
        return None

    provided_key = extract_auth_token(request)
    if not verify_auth_token(provided_key, expected_key):
        return ("Unauthorized: Valid API key required", 401)

    return None


MISSING_API_KEY_WARNING = (
    "[Security] API_KEY is not set: /status, /analytics (and their /system aliases), /metrics (when on), the "
    "transcription routes (/asr, /v1/audio/*) and language detection (/detect-language, /detectlang) "
    "are reachable without authentication, so keep the port on your own network. Setting API_KEY closes them "
    "to every client that sends no key, and Bazarr can't send one."
)
MISSING_ADMIN_KEY_WARNING = (
    "[Security] Neither ADMIN_API_KEY nor API_KEY is set: settings, purge and log-download routes, task "
    "history and detail are guarded only by an Origin/Referer check, which is not authentication. Set "
    "ADMIN_API_KEY before publishing the service beyond localhost. Bazarr works on without a key then."
)


def log_unauthenticated_exposure_warning() -> None:
    """Warn at startup about the routes that no key guards, naming the key to set."""
    web_pages.log_unusable_hosts()
    if get_api_key():
        return
    logger.warning(MISSING_API_KEY_WARNING)
    if get_admin_api_key():
        web_pages.log_names("API_KEY", "web pages such as /docs can start jobs")
        return
    logger.warning(MISSING_ADMIN_KEY_WARNING)
    web_pages.log_names("ADMIN_API_KEY", "the dashboard's history and settings work")


API_KEY_PROTECTED_PATHS = frozenset(
    {
        "/status",
        "/system/stats",
        "/metrics",
        # /history and /system/history are behind the admin guard instead (they carry transcripts).
        "/analytics",
        "/system/analytics",
        "/asr",
        "/v1/audio/transcriptions",
        "/v1/audio/translations",
        "/detect-language",
        "/detectlang",
    }
)


#: The ones that start a job when they get a POST.
JOB_PATHS = frozenset({"/asr", "/v1/audio/transcriptions", "/v1/audio/translations", "/detect-language", "/detectlang"})


def verify_api_path_request(request: Request) -> Optional[tuple[str, int]]:
    """Apply API_KEY checks only to documented general API surfaces, and without that key the page check to new jobs."""
    if request.method == "OPTIONS" or request.url.path not in API_KEY_PROTECTED_PATHS:
        return None
    if get_api_key():
        return verify_api_request(request)
    return _verify_job_page(request)


def _verify_job_page(request: Request) -> Optional[tuple[str, int]]:
    """A web page has to be one of ours to start a job. A program names no page and isn't asked."""
    if request.method != "POST" or request.url.path not in JOB_PATHS or _is_wildcard_cors_enabled():
        return None
    refused = web_pages.refusal(request, _listed_cors_origins())
    return (refused, 403) if refused else None


def api_key_rejection_response(request: Request) -> Optional[JSONResponse]:
    """Return a 401 or 403 JSON response when a protected API path is unauthorized."""
    auth_err = verify_api_path_request(request)
    if not auth_err:
        return None
    message, status_code = auth_err
    return JSONResponse(content={"error": message}, status_code=status_code)


def verify_admin_request(request: Request) -> Optional[tuple[str, int]]:
    """Verify a request for the settings, the log download, the clearing routes, or task history and detail.

    ADMIN_API_KEY when that is set, otherwise API_KEY when that is set, otherwise one of our own pages has to ask.
    """
    admin_key = get_admin_api_key()
    if admin_key:
        provided_key = extract_auth_token(request)
        if not verify_auth_token(provided_key, admin_key):
            return ("Unauthorized: Valid Admin API key required", 401)
        return None

    if get_api_key():
        return verify_api_request(request)

    return _verify_csrf_origin(request)


def _verify_csrf_origin(request: Request) -> Optional[tuple[str, int]]:
    """Without a key, these routes answer only to a page of ours (:mod:`modules.api.support.web_pages`)."""
    refused = web_pages.refusal(request, _listed_cors_origins(), page_required=True, key="ADMIN_API_KEY")
    return (refused, 403) if refused else None


def audit_log_admin_action(request: Request, action: str, details: str = "") -> None:
    """Log an administrative action for security auditing."""
    peer_ip = request.client.host if request.client else "unknown"
    forwarded_for = request.headers.get("X-Forwarded-For", "").strip() or "unknown"
    user_agent = request.headers.get("user-agent", "unknown")
    sent = request_utils.shown_fields({"forwarded_for": forwarded_for, "user_agent": user_agent, "details": details})
    logger.info(
        "[Security Audit] Admin action: '%s' | ClientPeer: %s | X-Forwarded-For: %s | UA: %s%s",
        action,
        peer_ip,
        sent["forwarded_for"],
        sent["user_agent"],
        f" | {sent['details']}" if details else "",
    )
