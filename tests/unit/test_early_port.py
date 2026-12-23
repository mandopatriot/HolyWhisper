"""OPEN_PORT_FIRST: a client that asks while the server still loads its libraries waits, and isn't refused."""

import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from modules import early_port

_ROOT = Path(__file__).resolve().parents[2]
#: Loaded by Python itself: any free port takes the place of 9000, and ``socket.opened`` lists what was opened.
_ANY_PORT = """import socket
real, socket.opened = socket.create_server, []
socket.create_server = lambda address, **how: socket.opened.append(real((address[0], 0), **how)) or socket.opened[-1]
"""


@pytest.fixture(name="port")
def _port(monkeypatch):
    """A free port in place of 9000, on this machine only."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setattr(early_port, "PORT", port)
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("OPEN_PORT_FIRST", "true")
    return port


def test_the_port_takes_connections_before_anybody_serves_it(port):
    """The system keeps the connection and what was sent until the server reads it."""
    listeners = early_port.open_port()
    assert listeners is not None
    with listeners[0], socket.create_connection(("127.0.0.1", port), 5) as client:
        client.sendall(b"GET /asr")
        served, _ = listeners[0].accept()
        with served:
            assert served.recv(8) == b"GET /asr"


@pytest.mark.parametrize("value", ["", "false", "off"])
def test_off_leaves_it_to_uvicorn(port, monkeypatch, value):
    """As before the setting, and so does a port that is in use, which uvicorn reports."""
    with socket.create_server(("127.0.0.1", port)):
        assert early_port.open_port() is None
    monkeypatch.setenv("OPEN_PORT_FIRST", value)
    assert early_port.open_port() is None


@pytest.mark.parametrize("value", ["true", ""])
def test_the_start_opens_it_before_the_first_library(tmp_path, value):
    """The stand-in for FastAPI says which ports are open when the first of the imports begins."""
    (tmp_path / "fastapi.py").write_text(
        "import socket, time\nprint([one.getsockname()[1] for one in socket.opened], flush=True)\ntime.sleep(30)\n", encoding="utf-8"
    )
    (tmp_path / "sitecustomize.py").write_text(_ANY_PORT, encoding="utf-8")
    env = os.environ | {"PYTHONPATH": str(tmp_path), "OPEN_PORT_FIRST": value, "HOST": "127.0.0.1"}
    with subprocess.Popen([sys.executable, "holywhisper.py"], cwd=_ROOT, env=env, stdout=subprocess.PIPE, text=True) as server:
        assert server.stdout is not None
        ports = server.stdout.readline()
        server.send_signal(signal.SIGTERM)
        assert server.wait(10) == 0
    assert ports.startswith("[") and (ports != "[]\n") == bool(value)
