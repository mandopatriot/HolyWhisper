"""The log has one pair of lines per request, written by the app, on the server as it really runs."""

import base64
import http.client
import io
import logging
import threading
import time

import pytest
import uvicorn

import holywhisper
from modules.api.support import clean_stop
from modules.core import logging_setup

_KEY = base64.b64encode(bytes(16)).decode()
_UPGRADE = {"Connection": "Upgrade", "Upgrade": "websocket", "Sec-WebSocket-Version": "13", "Sec-WebSocket-Key": _KEY}


@pytest.fixture(name="ask")
def _ask(monkeypatch):
    """Send a request to the app under the settings clean_stop.serve gives uvicorn; ``ask.log`` is what was logged."""
    settings = []
    monkeypatch.setattr("modules.api.support.clean_stop._Server.run", lambda server, _sockets: settings.append(server.config))
    with pytest.raises(SystemExit):
        clean_stop.serve(holywhisper.create_app(testing=True), "127.0.0.1", 0)
    server = uvicorn.Server(settings[0])
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]

    log = logging.StreamHandler(io.StringIO())
    log.setFormatter(logging_setup.OneLineFormatter("%(levelname)s %(message)s"))
    logging.root.addHandler(log)
    monkeypatch.setattr(logging.root, "level", logging.INFO)

    def ask(method: str, path: str, headers: dict | None = None) -> int:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        connection.request(method, path, headers=headers or {})
        status = connection.getresponse().status
        connection.close()
        return status

    ask.log = log.stream.getvalue
    yield ask
    logging.root.removeHandler(log)
    server.should_exit = True
    thread.join(20)


def test_every_request_is_logged_without_its_private_parameters(ask, monkeypatch):
    """Answered, refused, unknown or an attempt at a WebSocket: the path and the status, never the rest of the address."""
    monkeypatch.setenv("API_KEY", "k")
    asked = [("GET", "/help", None, 200), ("POST", "/asr", None, 401), ("GET", "/nope", None, 404), ("GET", "/nope/ws", _UPGRADE, 404)]

    for method, path, headers, status in asked:
        assert ask(method, f"{path}?language=en&initial_prompt=private", headers) == status

    log = ask.log()
    assert "private" not in log
    assert [f"<<< {method} {path} [{status}]" in log for method, path, _headers, status in asked] == [True] * 4
    assert log.count("Params: language=en") == 4


def test_polls_stay_out_of_the_log_until_one_is_refused(ask, monkeypatch):
    """A dashboard asks every 2 seconds. Its first refusal is worth a line, the next ones aren't."""
    assert [ask("GET", path) for path in ("/health", "/status")] == [200, 200]
    assert "INFO" not in ask.log()

    monkeypatch.setenv("API_KEY", "k")
    assert [ask("GET", "/status", {"X-Forwarded-For": "192.0.2.7"}) for _ in range(3)] == [401] * 3

    assert ask.log().count("Refused: /status [401] [Source: 192.0.2.7]") == 1


@pytest.mark.parametrize("path", ["/status", "/help"])
@pytest.mark.parametrize("header", ["X-Forwarded-For", "Content-Type"])
def test_a_long_header_leaves_a_short_line(ask, monkeypatch, path, header):
    """Without a key anybody could fill the log, and the list of clients already refused, with a header of a megabyte."""
    monkeypatch.setenv("API_KEY", "k")
    ask("GET", path, {header: "B" * 60_000})
    lines = ask.log().splitlines()
    assert lines and max(map(len, lines)) < 1000


def test_a_long_number_leaves_a_short_line(ask):
    """Zeros in front of a length are allowed, any number of them."""
    ask("GET", "/help", {"Content-Length": "0" * 60_000})
    lines = ask.log().splitlines()
    assert any("Body: 000" in line for line in lines) and max(map(len, lines)) < 1000


@pytest.mark.parametrize("address", [f"/{'B' * 50_000}", f"/help?language={'B' * 50_000}"], ids=["path", "language"])
def test_a_long_address_leaves_a_short_line(ask, address):
    """The server takes one of up to 64 KB."""
    ask("GET", address)
    lines = ask.log().splitlines()
    assert lines and max(map(len, lines)) < 1200
