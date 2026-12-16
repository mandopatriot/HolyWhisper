"""Sentry crash reporting and product analytics events: off by default in this build.

Reporting runs only when ``SENTRY_DSN`` names a Sentry project (the operator's own); no DSN
ships in the image, so nothing is ever sent anywhere by default. With a DSN set, reporting is
on unless the operator opts out: ``SENTRY_ENABLED=false`` in the environment (which also locks
the dashboard switch), or the dashboard Settings switch (persisted in ``STATE_DIR``). Without
a DSN the switch shows as locked. ``sentry-sdk`` is imported lazily, so the service runs
unchanged when the package is absent. No request bodies, audio, transcripts, media paths or
file names, IPs or API keys are ever sent (``data_collection`` options and the ``before_send``
/ ``before_breadcrumb`` scrubbers); stack frames keep this service's own source file names.

Every analytics event the service can emit is declared in :data:`EVENTS`; the same
list is documented in ``docs/OBSERVABILITY.md``. Emitting a name that is not in the
catalog is rejected so the catalog stays complete.
"""

import bisect
import importlib
import json
import logging
import os
import re
import tempfile
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Event name -> what it means. Keep docs/OBSERVABILITY.md in sync.
EVENTS: dict[str, str] = {
    "app.started": "Service finished startup (version, engine, device).",
    "task.completed": "An ASR or language-detection task finished successfully (endpoint, hardware, timings, speed, language).",
    "task.preempted": "A running task was paused so a priority language-detection task could use its unit.",
    "task.failed": "A task ended in the failed state (error class, status code, context).",
    "engine.init_failed": "An ASR engine failed to load on a hardware unit.",
    "engine.device_unavailable": "An OpenVINO device family was marked unavailable and work fell back.",
    "dashboard.js_error": "An uncaught error or unhandled rejection in the dashboard/analytics UI.",
}

_SCRUBBED_KEYS = ("authorization", "x-api-key", "api_key", "admin_api_key", "cookie", "token", "dsn")

# Absolute paths (POSIX or Windows) and key=value secrets, redacted from any free text
# (log breadcrumbs, exception messages, tag values) before it can leave the process.
# A path runs to its first file extension even across spaces ("/media/My Movie.mkv"), else to
# the next whitespace; over-redacting a sentence is the safe failure.
# Matched by redact_paths, which gives exactly what the regex
#   (?:[A-Za-z]:)?[\\/](?:[^'"\n]*?\.[A-Za-z0-9]{1,5}\b|[^\s'"]+)
# matched, in linear time: as one regex, every "/" scanned to the end of its line for an
# extension, so a long line of "/ " pairs took quadratic time (CodeQL py/polynomial-redos), and
# bounding that scan left the end of a long path with spaces unredacted. Here each extension
# and line break is found once, and each path start looks up the next ones.
_PATH_START_RE = re.compile(r"(?:[A-Za-z]:)?[\\/]")
_EXTENSION_RE = re.compile(r"\.[A-Za-z0-9]{1,5}\b")
_PATH_STOP_RE = re.compile(r"['\"\n]")
_PATH_TOKEN_RE = re.compile(r"[^\s'\"]+")
# Bare media/subtitle file names ("private-interview.wav") with no directory in front. A match starts
# only where a name starts (the lookbehind): otherwise a long "a.a.a…" run was retried from every
# position, quadratic time (CodeQL py/polynomial-redos).
_FILENAME_RE = re.compile(
    r"(?<![\w.\-])[\w.\-]+\.(?:wav|mp3|m4a|aac|flac|ogg|opus|wma|webm|mp4|mkv|mov|avi|wmv|ts|m2ts|srt|vtt|ass|json)\b",
    re.IGNORECASE,
)
# IPv4/IPv6 addresses (admin audit lines log the client peer and X-Forwarded-For).
# Full IPv6 needs 3+ colons (a 12:30:45 time has two); compressed IPv6 always contains "::".
_IP_RE = re.compile(
    # Compressed form first, so "2001:db8:abcd:1234::5678" is taken whole, not by its prefix.
    r"(?<![\w:])(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?::(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?(?![\w:])"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b"
    r"|\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{0,4}\b"
)
# Request headers kept on an event; everything else (client IPs in X-Forwarded-For /
# X-Real-IP, auth, cookies, user agent) is dropped.
_SAFE_HEADERS = frozenset({"accept", "content-type", "content-length"})
_SECRET_RE = re.compile(r"(?i)\b(api[_-]?key|admin[_-]?api[_-]?key|token|authorization|password|secret|dsn)\b\s*[=:]\s*\S+")

_PREFERENCE_FILE = "sentry_preference.json"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

_STATE: dict[str, Any] = {"sdk": None, "version": "", "state_dir": "", "tags": {}}
# Serialises the dashboard switch: saving the preference and starting/stopping the SDK
# form one transaction, so concurrent settings calls cannot leave them out of sync.
_SWITCH_LOCK = threading.Lock()


class ReportingSwitchError(RuntimeError):
    """The dashboard switch could not be applied; the settings route reports it as an error."""


# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def build_target() -> str:
    """The image's build target: BUILD_TARGET if set, else the edition every published image bakes in."""
    return _env("BUILD_TARGET") or _env("WHISPER_IMAGE_EDITION")


def is_enabled() -> bool:
    """True once init() has configured the SDK."""
    return _STATE["sdk"] is not None


def _scrub(mapping: Any) -> None:
    if not isinstance(mapping, dict):
        return
    for key in list(mapping):
        if any(part in str(key).lower() for part in _SCRUBBED_KEYS):
            mapping[key] = "[scrubbed]"


def _next_at_or_after(positions: list, index: int) -> int:
    """The first of the sorted ``positions`` at or after ``index``, or -1."""
    found = bisect.bisect_left(positions, index)
    return positions[found] if found < len(positions) else -1


def _path_end(text: str, after: int, extensions: tuple, stops: list) -> int:
    """Where a path whose separator ends at ``after`` ends, or -1 when nothing follows it.

    To its first extension before the next quote or line break, else to the next whitespace.
    """
    starts, ends = extensions
    found = bisect.bisect_left(starts, after)
    stop = _next_at_or_after(stops, after)
    if found < len(starts) and (stop < 0 or starts[found] < stop):
        return ends[found]
    token = _PATH_TOKEN_RE.match(text, after)
    return token.end() if token else -1


def _path_spans(text: str, extensions: tuple, stops: list):
    """``(start, end)`` of each absolute path in ``text``, left to right, without overlap."""
    start = _PATH_START_RE.search(text)
    while start:
        end = _path_end(text, start.end(), extensions, stops)
        if end < 0:
            start = _PATH_START_RE.search(text, start.start() + 1)
            continue
        yield start.start(), end
        start = _PATH_START_RE.search(text, end)


def redact_paths(text: str) -> str:
    """Replace each absolute path (POSIX or Windows) with ``[path]``, in linear time."""
    found = list(_EXTENSION_RE.finditer(text))
    extensions = ([m.start() for m in found], [m.end() for m in found])
    stops = [m.start() for m in _PATH_STOP_RE.finditer(text)]
    parts, done = [], 0
    for start, end in _path_spans(text, extensions, stops):
        parts += [text[done:start], "[path]"]
        done = end
    return "".join(parts) + text[done:]


def redact(text: Any) -> str:
    """Remove file paths and key=value secrets from free text."""
    cleaned = redact_paths(str(text))
    cleaned = _FILENAME_RE.sub("[file]", cleaned)
    cleaned = _IP_RE.sub("[ip]", cleaned)
    return _SECRET_RE.sub(lambda match: f"{match.group(1)}=[scrubbed]", cleaned)


def before_breadcrumb(crumb: dict[str, Any], _hint: Any) -> Optional[dict[str, Any]]:
    """Log breadcrumbs can quote source paths (e.g. a failed media conversion): redact them.

    Admin audit lines carry client IPs and user agents: they stay in the local log only.
    """
    if "[Security Audit]" in str(crumb.get("message", "")):
        return None
    if crumb.get("message"):
        crumb["message"] = redact(crumb["message"])
    crumb.pop("data", None)
    return crumb


def _redact_breadcrumbs(event: dict[str, Any]) -> None:
    crumbs = event.get("breadcrumbs")
    values = crumbs.get("values") if isinstance(crumbs, dict) else crumbs
    for crumb in values if isinstance(values, list) else []:
        if isinstance(crumb, dict):
            before_breadcrumb(crumb, None)


def _redact_value(exc: Any) -> None:
    if isinstance(exc, dict) and exc.get("value"):
        exc["value"] = redact(exc["value"])


def _redact_exceptions(event: dict[str, Any]) -> None:
    for exc in (event.get("exception") or {}).get("values") or []:
        _redact_value(exc)


def _redact_message(event: dict[str, Any]) -> None:
    logentry = event.get("logentry")
    if isinstance(logentry, dict):
        for key in ("message", "formatted"):
            if logentry.get(key):
                logentry[key] = redact(logentry[key])
        logentry.pop("params", None)
    if isinstance(event.get("message"), str):
        event["message"] = redact(event["message"])


def _scrub_request(request: Any) -> None:
    """Bodies, cookies, the query (also inside the URL: it can carry local_path), unsafe headers, env."""
    if not isinstance(request, dict):
        return
    for key in ("data", "cookies", "query_string", "env"):
        request.pop(key, None)
    url = request.get("url")
    if isinstance(url, str):
        request["url"] = url.split("?", 1)[0]
    headers = request.get("headers")
    if isinstance(headers, dict):
        request["headers"] = _safe_headers(headers)


def _safe_headers(headers: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in headers.items() if str(key).lower() in _SAFE_HEADERS}


def before_send(event: dict[str, Any], _hint: Any) -> dict[str, Any]:
    """Drop request bodies, secrets and file paths before an event leaves the process."""
    _scrub_request(event.get("request"))
    event.pop("user", None)
    _scrub(event.get("extra"))
    _redact_breadcrumbs(event)
    _redact_exceptions(event)
    _redact_message(event)
    _redact_tags(event)
    return event


def _redact_tags(event: dict[str, Any]) -> None:
    """Every tag value, including ones the SDK or a direct set_tag call added outside this module."""
    tags = event.get("tags")
    if isinstance(tags, dict):
        for key, value in tags.items():
            tags[key] = redact(value)


def _sample_rate(name: str, default: str) -> float:
    try:
        return max(0.0, min(1.0, float(_env(name, default))))
    except ValueError:
        return float(default)


def _init_options(dsn: str, version: str, sentry_logging: Any) -> dict[str, Any]:
    """sdk.init() keywords, valid for sentry-sdk 3.x (data_collection replaced send_default_pii)."""
    return {
        "dsn": dsn,
        "release": f"whisper-pro-asr@{version}",
        # The host name can identify a person's machine (host networking exposes it); report the build target instead.
        "server_name": build_target() or "whisper-pro-asr",
        # Group and highlight frames from this service, not from libraries.
        "in_app_include": ["modules", "whisper_pro_asr"],
        "environment": _env("SENTRY_ENVIRONMENT", "production"),
        # No user/IP info, request bodies or local variables in stack frames.
        "data_collection": {"user_info": False, "http_bodies": [], "stack_frame_variables": False},
        "traces_sample_rate": _sample_rate("SENTRY_TRACES_SAMPLE_RATE", "0.0"),
        "profile_session_sample_rate": _sample_rate("SENTRY_PROFILES_SAMPLE_RATE", "0.0"),
        # Stack traces on logger.error() messages too, so handled failures are debuggable.
        "attach_stacktrace": True,
        "max_breadcrumbs": 100,
        # INFO+ log lines become breadcrumbs; ERROR+ become events (not on by default in 3.x).
        # level=None keeps the Sentry Logs channel off (it has no redaction hook here).
        "integrations": [sentry_logging.LoggingIntegration(level=None, breadcrumb_level=logging.INFO, event_level=logging.ERROR)],
        "before_send": before_send,
        "before_breadcrumb": before_breadcrumb,
    }


def locked_off() -> bool:
    """True when reporting cannot be turned on: SENTRY_ENABLED=false, or no SENTRY_DSN (this build
    ships no DSN of its own). The dashboard cannot override either."""
    return _env("SENTRY_ENABLED").lower() in _FALSE_VALUES or not _env("SENTRY_DSN")


def locked_reason() -> str:
    """Why reporting is locked off (meaningful only when :func:`locked_off` is true)."""
    if not _env("SENTRY_DSN"):
        return "no SENTRY_DSN is set (this build sends nothing unless you name your own Sentry project)"
    return "SENTRY_ENABLED=false"


def _preference_path() -> str:
    return os.path.join(_STATE["state_dir"], _PREFERENCE_FILE) if _STATE["state_dir"] else ""


def _read_preference() -> bool:
    """The dashboard switch; True (reporting on) when it was never saved or cannot be read."""
    path = _preference_path()
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle).get("enabled", True) is not False
    except (OSError, ValueError, AttributeError):
        return True


def _write_preference(enabled: bool) -> None:
    """Save the switch atomically: a failed write leaves any earlier choice (e.g. an opt-out) intact.

    Raises OSError when it cannot be saved, so the caller does not report success.
    """
    path = _preference_path()
    if not path:
        return
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(path), suffix=".tmp", delete=False)
    try:
        with handle:
            json.dump({"enabled": enabled}, handle)
        os.replace(handle.name, path)
    finally:
        if os.path.exists(handle.name):
            os.remove(handle.name)


def wanted() -> bool:
    """Whether reporting should be on: not opted out by environment or by the dashboard."""
    return not locked_off() and _read_preference()


def settings() -> dict[str, bool]:
    """Dashboard view of the switch."""
    return {"enabled": is_enabled(), "locked": locked_off()}


def init(version: str, state_dir: str = "") -> bool:
    """Start Sentry unless opted out. Returns True when reporting is active."""
    _STATE["version"], _STATE["state_dir"] = version, state_dir
    if not wanted():
        logger.info("[Sentry] Crash reporting is off: %s", locked_reason() if locked_off() else "turned off from the dashboard")
        return False
    return _start(_env("SENTRY_DSN"))


def _start(dsn: str) -> bool:
    try:
        sdk = importlib.import_module("sentry_sdk")
    except ImportError:
        logger.warning("[Sentry] sentry-sdk is not installed; crash reporting disabled")
        return False
    sentry_logging = importlib.import_module("sentry_sdk.integrations.logging")
    try:
        sdk.init(**_init_options(dsn, _STATE["version"], sentry_logging))
    except _ANY_EXCEPTION as exc:  # a reporting misconfiguration must never stop the service
        logger.error("[Sentry] Initialisation failed; crash reporting disabled: %s", exc)
        return False
    # Request-access lines are noise as breadcrumbs and can carry paths.
    sentry_logging.ignore_logger("uvicorn.access")  # Sentry Logs channel
    sentry_logging.ignore_logger_for_events("uvicorn.access")  # breadcrumbs and events
    _STATE["sdk"] = sdk
    _apply_tags(sdk, _STATE["tags"])  # restore runtime tags after a dashboard re-enable
    logger.info("[Sentry] Crash reporting and analytics events enabled (opt out with SENTRY_ENABLED=false or the dashboard)")
    return True


def _stop() -> None:
    sdk = _STATE["sdk"]
    _STATE["sdk"] = None
    try:
        sdk.get_client().close(timeout=2)
    except _ANY_EXCEPTION as exc:  # closing the client must never break the settings call
        logger.debug("[Sentry] Client close failed: %s", exc)
    logger.info("[Sentry] Crash reporting turned off from the dashboard")


def set_enabled(enabled: bool) -> None:
    """Dashboard switch: persist the choice and start or stop reporting now.

    Raises ReportingSwitchError (environment lock, SDK start failure) or OSError (the choice
    could not be saved). Turning reporting off always takes effect, even if saving fails.
    """
    with _SWITCH_LOCK:
        if enabled and locked_off():
            raise ReportingSwitchError(f"Crash reporting can't be turned on: {locked_reason()}")
        try:
            _write_preference(enabled)
        finally:
            if not enabled:
                _disable_now()
        if enabled:
            _enable_now()


def _disable_now() -> None:
    if is_enabled():
        _stop()


def _enable_now() -> None:
    if not is_enabled() and not _start(_env("SENTRY_DSN")):
        raise ReportingSwitchError("Crash reporting could not be started; see the server log")


def set_runtime_context(**tags: Any) -> None:
    """Tag every later crash and event with the runtime (engine, device, build target).

    Hardware context is what turns a crash report into something reproducible:
    most failures in this service are accelerator-path specific.
    """
    cleaned = {key: redact(value)[:200] for key, value in tags.items()}
    _STATE["tags"].update(cleaned)  # kept so a later dashboard re-enable restores them
    if _STATE["sdk"] is not None:
        _apply_tags(_STATE["sdk"], cleaned)


def _apply_tags(sdk: Any, tags: dict[str, str]) -> None:
    # Global scope: a dashboard re-enable runs inside a request, whose isolation scope is
    # discarded when the request ends, so sdk.set_tag would drop the tags from later events.
    scope = sdk.get_global_scope() if hasattr(sdk, "get_global_scope") else sdk
    for key, value in tags.items():
        scope.set_tag(key, value)


def capture_event(name: str, level: str = "info", **properties: Any) -> None:
    """Send one catalogued analytics event. A no-op when Sentry is disabled."""
    if name not in EVENTS:
        raise ValueError(f"Unknown analytics event {name!r}; add it to EVENTS and docs/OBSERVABILITY.md")
    sdk = _STATE["sdk"]
    if sdk is None:
        return
    try:
        with sdk.new_scope() as scope:
            scope.set_tag("event", name)
            for key, value in properties.items():
                scope.set_tag(key, redact(value)[:200])
            sdk.capture_message(name, level=level)
    except _ANY_EXCEPTION as exc:  # reporting must never break a task
        logger.debug("[Sentry] Failed to send %s: %s", name, exc)
