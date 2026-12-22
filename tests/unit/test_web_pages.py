"""Which web pages may use the routes that no key protects, and what the others are told."""

import logging

import pytest
from starlette.requests import Request

from modules.api.support import security, web_pages

_KEYS = ("API_KEY", "WHISPER_API_KEY", "ADMIN_API_KEY", "TRUSTED_HOSTS", "CORS_ORIGINS", "CORS_ALLOWED_ORIGINS", "CORS_ALLOW_ALL")


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    for name in _KEYS:
        monkeypatch.delenv(name, raising=False)


def _request(host: str, path: str = "/settings", method: str = "POST", **headers: str) -> Request:
    sent = {"host": host, **{name.replace("_", "-"): value for name, value in headers.items()}}
    raw = [(name.encode(), value.encode("latin-1")) for name, value in sent.items()]
    return Request({"type": "http", "method": method, "path": path, "headers": raw, "client": ("192.0.2.1", 1)})


@pytest.mark.parametrize(
    "name",
    ["10.0.0.5", "127.0.0.1", "fd00::5", "nas", "my_app", "localhost", "nas.local", "nas.lan", "nas.home", "docker.internal"]
    + ["nas.localdomain", "app.localhost", "nas.home.arpa", "nas.fritz.box"],
)
def test_names_of_a_home_network(name):
    """IP addresses, names without a dot and the endings no public domain has."""
    assert web_pages.is_home_name(name)


@pytest.mark.parametrize(
    "name",
    ["evil-fritz.box", "fritz.box.example.com", "lan.example.com", "nas.lan.example.com", "10.0.0.5.example.com", "example.com"]
    + ["nas.", "nas.lan.", "10.0.0.5.", "167772165", "0xa000005", "0x", "0xa.0.0.5", "10.5", "010.0.0.5", "10.0.0.5.6"]
    + ["", ".lan", "a..lan", "nas lan", "nas\n", "n\u00e4s"],
)
def test_names_that_only_look_like_one(name):
    """Only a whole ending counts, and only an IP address in its normal form."""
    assert not web_pages.is_home_name(name)


@pytest.mark.parametrize(
    ("page", "host"),
    [
        ("http://10.0.0.5:9000", "10.0.0.5:9000"),
        ("http://[fd00::5]:9000", "[fd00::5]:9000"),
        ("http://NAS:9000", "nas:9000"),
        ("http://nas.fritz.box:9000", "nas.fritz.box:9000"),
        ("http://nas", "nas:80"),
        ("https://whisper.example.org", "whisper.example.org"),
        ("https://whisper.example.org", "whisper.example.org:443"),
    ],
)
def test_a_page_at_our_own_address(page, host):
    """By a home name, or by any name that https vouches for. A Referer has a path, and counts when there is no Origin."""
    for headers in ({"origin": page}, {"referer": f"{page}/dashboard"}):
        assert security.verify_admin_request(_request(host, **headers)) is None
        assert security.verify_api_path_request(_request(host, "/asr", **headers)) is None


@pytest.mark.parametrize(
    ("page", "host", "says"),
    [
        ("http://whisper.example.org:9000", "whisper.example.org:9000", "Set TRUSTED_HOSTS=whisper.example.org and restart"),
        ("http://whisper.example.org.:9000", "whisper.example.org.:9000", "Set TRUSTED_HOSTS=whisper.example.org and restart"),
        ("http://nas:9001", "nas:9000", "add http://nas:9001 to CORS_ORIGINS"),
        ("http://nas", "nas:9000", "sent by a web page at http://nas."),
        ("https://app.example.com", "nas:9000", "set TRUSTED_HOSTS=app.example.com"),
        ("chrome-extension://abcdef", "nas:9000", "add chrome-extension://abcdef to CORS_ORIGINS"),
        ("chrome-extension://nas", "nas", "add chrome-extension://nas to CORS_ORIGINS"),
        ("http://a<b>.example.com", "nas", "http://ab.example.com"),
        ("http://" + "a" * 300, "nas", "TRUSTED_HOSTS=" + "a" * 100 + "."),
        ("null", "nas:9000", "doesn't say where it is"),
        ("http://[fd00::5", "nas:9000", "doesn't say where it is"),
    ],
)
def test_any_other_page_is_told_what_to_set(page, host, says):
    """The settings and a new job answer alike."""
    for path in ("/settings", "/asr"):
        verify = security.verify_admin_request if path == "/settings" else security.verify_api_path_request
        text, status = verify(_request(host, path, origin=page, referer="http://nas:9000/dashboard"))
        assert (status, says in text) == (403, True), text


def test_the_key_is_named_where_it_helps():
    """ADMIN_API_KEY opens the settings. API_KEY would lock out programs that send no key, so a job doesn't name it."""
    page = {"origin": "http://whisper.example.org"}
    assert security.verify_admin_request(_request("whisper.example.org", **page))[0].endswith("restart, or set ADMIN_API_KEY.")
    assert security.verify_api_path_request(_request("whisper.example.org", "/asr", **page))[0].endswith("and restart.")


@pytest.mark.parametrize("host", ["10.0.0.5:9000", "holywhisper:9000", "whisper.example.org"])
@pytest.mark.parametrize("path", sorted(security.JOB_PATHS))
def test_a_program_names_no_page_and_starts_jobs(host, path):
    """Bazarr and the HolyArrs plugin, under any name. The settings still want to know the page."""
    assert security.verify_api_path_request(_request(host, path)) is None
    assert security.verify_api_path_request(_request(host, path, sec_fetch_site="same-origin")) is None
    assert security.verify_api_path_request(_request(host, path, sec_fetch_site="cross-site"))[1] == 403
    assert security.verify_admin_request(_request(host)) == ("Forbidden: Origin or Referer header required", 403)


@pytest.mark.parametrize("asked", ["GET /asr", "OPTIONS /asr", "GET /status", "GET /analytics", "GET /docs"])
def test_reading_stays_open(asked):
    """Whatever page asks."""
    method, path = asked.split()
    assert security.verify_api_path_request(_request("nas", path, method, origin="https://app.example.com")) is None


def test_listed_names_and_pages(monkeypatch):
    """TRUSTED_HOSTS has names, whatever the port or the Host a proxy sends. CORS_ORIGINS has whole addresses."""
    monkeypatch.setenv("TRUSTED_HOSTS", " Whisper.Example.org ,192.0.2.9")
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com, chrome-extension://abcdef")
    allowed = ["http://whisper.example.org:9000", "http://whisper.example.org.", "http://192.0.2.9", "https://app.example.com"]
    refused = ["http://a.whisper.example.org", "http://app.example.com", "https://app.example.com:8443", "chrome-extension://other"]
    for page in [*allowed, "chrome-extension://abcdef", "http://app.example.com:9000"]:
        assert security.verify_admin_request(_request("app.example.com:9000", origin=page)) is None, page
    for page in refused:
        assert security.verify_admin_request(_request("nas:9000", origin=page))[1] == 403, page


@pytest.mark.parametrize("setting", [("CORS_ORIGINS", "*"), ("CORS_ALLOW_ALL", "true")])
def test_cors_for_everyone_covers_jobs_only(monkeypatch, setting):
    """The settings keep their check."""
    monkeypatch.setenv(*setting)
    page = {"origin": "https://app.example.com"}
    assert security.verify_api_path_request(_request("nas", "/asr", **page)) is None
    assert security.verify_admin_request(_request("nas", **page))[1] == 403


def test_a_key_replaces_the_check(monkeypatch):
    """A browser never sends one by itself."""
    monkeypatch.setenv("API_KEY", "a")
    monkeypatch.setenv("ADMIN_API_KEY", "b")
    page = {"origin": "https://app.example.com"}
    assert security.verify_api_path_request(_request("nas", "/asr", x_api_key="a", **page)) is None
    assert security.verify_admin_request(_request("nas", x_api_key="b", **page)) is None


def test_a_refused_page_is_logged_once(caplog):
    """An open dashboard asks every 2 seconds."""
    for _ in range(3):
        security.verify_admin_request(_request("once.example.org", origin="http://once.example.org"))
    assert caplog.text.count("doesn't know the name once.example.org") == 1


def test_the_start_names_the_rule_and_unusable_entries(monkeypatch, caplog):
    """The names are in the log before anyone meets the 403. A wildcard or an address isn't a name, and trusts nothing."""
    monkeypatch.setenv("TRUSTED_HOSTS", "*, *.example.org, https://a.example.org, b.example.org:9000, c.example.org")
    with caplog.at_level(logging.INFO):
        security.log_unauthenticated_exposure_warning()

    assert "TRUSTED_HOSTS, which now has: c.example.org." in caplog.text
    left_out = [record.args[0] for record in caplog.records if record.levelno == logging.ERROR]
    assert left_out == ["*", "*.example.org", "https://a.example.org", "b.example.org:9000"]
    for name in ("x.example.org", "a.example.org", "b.example.org"):
        assert security.verify_admin_request(_request(name, origin=f"http://{name}"))[1] == 403


def test_the_start_says_nothing_about_names_with_an_admin_key(monkeypatch, caplog):
    """The key alone decides then."""
    monkeypatch.setenv("ADMIN_API_KEY", "b")
    with caplog.at_level(logging.INFO):
        security.log_unauthenticated_exposure_warning()
    assert "TRUSTED_HOSTS" not in caplog.text
