"""Which web pages may use the routes that no key protects.

A browser says in Origin or Referer which page a request comes from. A program such as Bazarr sends neither and isn't
asked. A page is ours when TRUSTED_HOSTS or CORS_ORIGINS lists it, or when it was opened at this server's own address,
by https or by a name that belongs to a home network.

The page's https isn't enough. A stranger's page can come by https from the stranger's own server, whose name then
leads here (DNS rebinding), and what it asks for here comes by plain http. So the request has to show that it went by
https too: ``Sec-Fetch-Site: same-origin`` from the browser, or ``X-Forwarded-Proto: https`` from the proxy. A script can
set the second one, but only together with the page's https does it count, and there it can't: a page opened by https
can't fetch plain http, a fetch from another page asks first (CORS), and forms and links set no headers.
"""

import functools
import ipaddress
import itertools
import logging
import os
import re
from typing import NamedTuple, Optional
from urllib.parse import urlsplit

from fastapi import Request

logger = logging.getLogger(__name__)

#: No public domain ends like this, except .fritz.box, which is the home network of AVM's routers.
HOME_ENDINGS = (".local", ".lan", ".home", ".internal", ".localdomain", ".localhost", ".home.arpa", ".fritz.box")
_NAME = re.compile(r"[a-z0-9_-]+(\.[a-z0-9_-]+)*")
_NUMBER = re.compile(r"[0-9]+|0x[0-9a-f]*")
_DEFAULT_PORTS = {"http": 80, "https": 443}
_NO_ADDRESS = "Forbidden: sent by a web page that doesn't say where it is."


class _Address(NamedTuple):
    scheme: str
    name: str
    port: Optional[int]


def _address(text: str) -> Optional[_Address]:
    """The part of a page's address that says where it is, or None for a text without one, such as ``null``."""
    try:
        parts = urlsplit(text)
        name, port = parts.hostname, parts.port or _DEFAULT_PORTS.get(parts.scheme)
    except ValueError:
        return None
    return _Address(parts.scheme, name, port) if name else None


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def is_home_name(name: str) -> bool:
    """An IP address as it is normally written, a name without a dot, or a name with a home network's ending."""
    if _is_ip(name):
        return True
    if not _NAME.fullmatch(name):
        return False
    return name.endswith(HOME_ENDINGS) or ("." not in name and not _NUMBER.fullmatch(name))


def _host_entries() -> list[str]:
    entries = (entry.strip().lower() for entry in os.environ.get("TRUSTED_HOSTS", "").split(","))
    return [entry for entry in entries if entry]


def _is_whole_name(entry: str) -> bool:
    return _is_ip(entry) or bool(_NAME.fullmatch(entry))


def _is_listed(page: _Address, cors_origins: list[str]) -> bool:
    """TRUSTED_HOSTS has names, CORS_ORIGINS whole addresses."""
    if page.scheme in _DEFAULT_PORTS and page.name.removesuffix(".") in filter(_is_whole_name, _host_entries()):
        return True
    return page in map(_address, cors_origins)


def _is_own_address(page: _Address, host: str) -> bool:
    return page.scheme in _DEFAULT_PORTS and page == _address(f"{page.scheme}://{host}")


def _by_https(page: _Address, request: Request) -> bool:
    """Whether the page was opened by https and the request itself went by https too, up to the proxy at least."""
    first_proxy = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return page.scheme == "https" and (first_proxy == "https" or request.headers.get("sec-fetch-site") == "same-origin")


def _is_our_name(page: _Address, cors_origins: list[str], by_https: bool) -> bool:
    """For a page at our own address. A browser has checked the certificate of a name it opened by https."""
    if by_https or is_home_name(page.name):
        return True
    return page.name in {listed.name for listed in map(_address, cors_origins) if listed}


def _shown(text: str) -> str:
    """A name from a header, fit for an answer and a log line."""
    return re.sub(r"[^A-Za-z0-9._\-:\[\]/]", "", text)[:100]


def _refusal_without_a_page(request: Request, page_required: bool) -> Optional[str]:
    if page_required:
        return "Forbidden: Origin or Referer header required"
    return _NO_ADDRESS if request.headers.get("sec-fetch-site") == "cross-site" else None


def _unknown_name(name: str, key: str) -> str:
    other_way = f", or set {key}" if key else ""
    return f"Forbidden: this server doesn't know the name {name}. Set TRUSTED_HOSTS={name} and restart{other_way}."


def _other_page(name: str, address: str) -> str:
    return (
        f"Forbidden: sent by a web page at {address}. If that is your address for this server, set TRUSTED_HOSTS={name}. "
        f"If it's another page of yours, add {address} to CORS_ORIGINS. Then restart."
    )


def _refusal_of_page(source: str, request: Request, cors_origins: list[str], key: str) -> Optional[str]:
    page = _address(source)
    if not page:
        return _NO_ADDRESS
    name = _shown(page.name.removesuffix("."))
    if _is_listed(page, cors_origins):
        return None
    if not _is_own_address(page, request.headers.get("host", "").strip()):
        return _other_page(name, _shown("/".join(source.split("/")[:3])))
    return None if _is_our_name(page, cors_origins, _by_https(page, request)) else _unknown_name(name, key)


@functools.lru_cache(maxsize=256)
def _log_once(text: str) -> None:
    """An open dashboard asks every 2 seconds."""
    logger.warning("[Security] %s", text)


def refusal(request: Request, cors_origins: list[str], page_required: bool = False, key: str = "") -> Optional[str]:
    """The text of the 403 for a request from a page that isn't ours, or None.

    ``page_required``: a request that names no page is refused too. ``key``: the setting that opens the route another way.
    """
    source = request.headers.get("origin", "").strip() or request.headers.get("referer", "").strip()
    if source:
        text = _refusal_of_page(source, request, cors_origins, key)
    else:
        text = _refusal_without_a_page(request, page_required)
    if text:
        _log_once(text)
    return text


def log_names(setting: str, what: str) -> None:
    """Say at startup under which names ``what`` works without ``setting``."""
    names = ", ".join(filter(_is_whole_name, _host_entries())) or "none"
    logger.info(
        "[Security] Without %s, %s when opened by https, by an IP address, by a name without a dot or by a name ending in %s. "
        "Any other name has to be in TRUSTED_HOSTS, which now has: %s.",
        setting,
        what,
        ", ".join(HOME_ENDINGS),
        names,
    )


def log_unusable_hosts() -> None:
    """Say at startup which entries of TRUSTED_HOSTS are left out. ``*`` is one of them."""
    for entry in itertools.filterfalse(_is_whole_name, _host_entries()):
        logger.error("[Security] TRUSTED_HOSTS: %r is left out. Write whole names only, such as whisper.example.org.", entry)
