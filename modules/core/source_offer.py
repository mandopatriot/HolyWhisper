"""The service's offer of its own source to every user (AGPL-3.0 section 13).

The dashboard footer links to it, and ``/`` and ``/status`` return it as ``source`` with
``licence``. A modified version run as a network service sets ``HOLYWHISPER_SOURCE_URL`` to its
own source.
"""

import logging
import os
import re
import urllib.parse

from modules.core import config

logger = logging.getLogger(__name__)

DEFAULT_SOURCE_URL = "https://github.com/mandopatriot/HolyWhisper"
LICENCE = "AGPL-3.0-only"
_COMMIT_SHA = re.compile(r"[0-9a-f]{7,40}")


def _has_control_or_space(value: str) -> bool:
    return any(ch.isspace() or not ch.isprintable() for ch in value)


def _parts(value: str) -> urllib.parse.SplitResult | None:
    """The URL split up, or None when its host or port is malformed (http://[::1, host:notaport)."""
    try:
        parts = urllib.parse.urlsplit(value)
        _ = parts.port  # raises for a port that isn't a number in range
        return parts
    except ValueError:
        return None


def _plain_repository_url(parts: urllib.parse.SplitResult) -> bool:
    """No credentials, query or fragment, so /tree/<sha> can be appended to the path."""
    return "@" not in parts.netloc and not parts.query and not parts.fragment


def _http_url_without_credentials(value: str) -> bool:
    parts = _parts(value)
    return parts is not None and parts.scheme in ("http", "https") and bool(parts.hostname) and _plain_repository_url(parts)


def _acceptable(value: str) -> bool:
    """An http(s) URL with a host, and no credentials, query, fragment, whitespace or control characters."""
    return not _has_control_or_space(value) and _http_url_without_credentials(value)


def checked_source_url(raw: str | None) -> str:
    """The configured source URL when it's an http(s) URL with a host and no credentials, else the default.

    It goes into a dashboard href, where HTML escaping wouldn't stop a ``javascript:`` URL, and into
    public responses, so user info (``user:token@``) would be published. Anything else is logged.
    """
    value = (raw or "").strip()
    if not value:
        return DEFAULT_SOURCE_URL
    if _acceptable(value):
        return value.rstrip("/")
    logger.warning("[Config] HOLYWHISPER_SOURCE_URL must be a plain http(s) repository URL; using %s.", DEFAULT_SOURCE_URL)
    return DEFAULT_SOURCE_URL


def source_link(source_url: str, build: str) -> str:
    """The running version's source: the build's commit tree when ``build`` is a commit sha, else the repository."""
    return f"{source_url}/tree/{build}" if _COMMIT_SHA.fullmatch(build or "") else source_url


SOURCE_LINK = source_link(checked_source_url(os.environ.get("HOLYWHISPER_SOURCE_URL")), config.IMAGE_BUILD)
