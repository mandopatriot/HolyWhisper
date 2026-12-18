"""The service offers its source to every user (AGPL-3.0 section 13): a dashboard link and /status fields."""

import json

import pytest

from modules.core import source_offer
from modules.core.source_offer import DEFAULT_SOURCE_URL, checked_source_url, source_link
from modules.monitoring import dashboard_ui


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        ("0283ff6", "https://example.org/fork/tree/0283ff6"),
        ("a" * 40, "https://example.org/fork/tree/" + "a" * 40),
        ("", "https://example.org/fork"),
        ("none", "https://example.org/fork"),
        ("0283ff6; rm -rf /", "https://example.org/fork"),
    ],
)
def test_the_link_names_the_running_commit_when_the_build_is_a_sha(build, expected):
    """A commit sha links to that commit's tree; anything else falls back to the repository."""
    assert source_link("https://example.org/fork", build) == expected


@pytest.mark.parametrize("raw", ["https://example.org/fork/", "http://git.lan/fork"])
def test_an_http_source_url_is_kept(raw):
    """An http(s) URL with a host is used as given, without a trailing slash."""
    assert checked_source_url(raw) == raw.rstrip("/")


@pytest.mark.parametrize(
    "raw",
    [
        "javascript:alert(1)",
        "JavaScript:alert(1)",
        "data:text/html,x",
        "ftp://x.org/f",
        "//evil.org/x",
        "x.org",
        "https://user:token@example.org/fork",
        "https://token@example.org/fork",
        "https://example.org/fork\r\nX-Injected: 1",
        "https://example.org/fork with space",
        "https://example.org/fork\x00",
        "http://[::1",
        "https://example.org:notaport/fork",
        "https://example.org/fork?tab=readme",
        "https://example.org/fork#readme",
    ],
)
def test_any_other_source_url_falls_back_to_the_default_with_a_warning(raw, caplog):
    """Only http(s) URLs reach the dashboard's href; anything else is replaced by the default and logged."""
    with caplog.at_level("WARNING"):
        assert checked_source_url(raw) == DEFAULT_SOURCE_URL
    assert "must be a plain http(s) repository URL" in caplog.text
    assert "token" not in caplog.text


def test_an_unset_source_url_is_the_default():
    """With nothing set, the source is HolyWhisper's repository."""
    assert checked_source_url(None) == DEFAULT_SOURCE_URL


def test_the_dashboard_links_to_the_source(monkeypatch):
    """The dashboard's footer links to the source of the running version."""
    monkeypatch.setattr(source_offer, "SOURCE_LINK", "https://example.org/fork/tree/0283ff6")
    page = dashboard_ui.get_dashboard_html()
    assert 'href="https://example.org/fork/tree/0283ff6"' in page
    assert "{{SOURCE_LINK}}" not in page


def test_the_status_endpoint_names_the_source_and_licence(routes_client, monkeypatch):
    """/status itself returns the source link and the licence, for API-only clients."""
    monkeypatch.setattr(source_offer, "SOURCE_LINK", "https://example.org/fork/tree/0283ff6")
    status = json.loads(routes_client.get("/status").data)
    assert status["source"] == "https://example.org/fork/tree/0283ff6"
    assert status["licence"] == "AGPL-3.0-only"


def test_the_health_json_names_the_source_and_licence(routes_client, monkeypatch):
    """The root health check's JSON carries them too."""
    monkeypatch.setattr(source_offer, "SOURCE_LINK", "https://example.org/fork/tree/0283ff6")
    health = json.loads(routes_client.get("/", headers={"accept": "application/json"}).data)
    assert health["source"] == "https://example.org/fork/tree/0283ff6"
    assert health["licence"] == "AGPL-3.0-only"
