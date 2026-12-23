"""A restart while a client like the subtitle plugin has a piece at the server, with OPEN_PORT_FIRST on and off.

The client asks GET /asr right after it lost the connection and then at intervals (30 s in real life), and sends its piece again when
that answers. It has to get its answer once, and one restart may count as one time that the server went away.
"""

import contextlib
import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_PROBE_SEC = 0.5
#: 90 seconds of sound, more than the network's buffers hold.
_PIECE = os.urandom(90 * 32000)
#: The real port and the real serving. The first server never finishes a piece, the second one answers with its fingerprint.
_SERVER = """
import asyncio, hashlib, logging, sys, time
from modules import early_port
early_port.PORT, finishes = int(sys.argv[1]), sys.argv[2] == "second"
opened = early_port.open_port()
print("opened" if opened else "later", flush=True)
logging.getLogger("uvicorn.error").addHandler(logging.StreamHandler(sys.stdout))
logging.getLogger("uvicorn.error").setLevel(logging.INFO)
time.sleep(2 if finishes else 0)  # the libraries, so that the client asks during the start
from fastapi import FastAPI, Request
from modules.api.support import clean_stop
app = FastAPI()

@app.get("/asr")
def ready():
    return "ready"

@app.post("/asr")
async def piece(request: Request):
    sound = await request.body()
    print("piece", flush=True)
    await asyncio.sleep(0 if finishes else 600)
    return hashlib.sha256(sound).hexdigest()

clean_stop.serve(app, "127.0.0.1", early_port.PORT, opened)
"""


class _Plugin:
    """How the plugin's upload queue waits for a server."""

    def __init__(self, port):
        self.port, self.sent, self.went_away = port, 0, 0

    def _ask(self, method, sound=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        with contextlib.closing(connection):
            connection.request(method, "/asr", sound)
            return json.loads(connection.getresponse().read())

    def ready(self):
        """GET /asr, the plugin's question whether the server is there."""
        with contextlib.suppress(OSError):
            return self._ask("GET") == "ready"
        return False

    def wait(self):
        """Ask again at intervals until it is."""
        until = time.monotonic() + 60
        while not self.ready():
            assert time.monotonic() < until, "the server didn't come up"
            time.sleep(_PROBE_SEC)

    def send(self):
        """The answer to the piece, or None after three tries."""
        for _ in range(3):
            self.sent += 1
            try:
                return self._ask("POST", _PIECE)
            except OSError:
                self.went_away += not self.ready()
                self.wait()
        return None


@contextlib.contextmanager
def _server(port, which, first):
    env = os.environ | {"OPEN_PORT_FIRST": first, "HOST": "127.0.0.1"}
    command = [sys.executable, "-c", _SERVER, str(port), which]
    with subprocess.Popen(command, cwd=_ROOT, env=env, stdout=subprocess.PIPE, text=True) as server:
        try:
            yield server
        finally:
            server.kill()


@pytest.mark.parametrize("first", ["true", "false"])
def test_a_piece_at_work_gets_one_answer_after_a_restart(first):
    """It goes out twice, once to each server, and only the second one answers. The log says that this one runs, as owners look for."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    plugin = _Plugin(port)
    with ThreadPoolExecutor(1) as pool:
        with _server(port, "first", first) as server:
            plugin.wait()
            answer = pool.submit(plugin.send)
            assert _until(server, "piece")[0] == ("opened" if first == "true" else "later")
        with _server(port, "second", first) as server:
            assert answer.result(90) == hashlib.sha256(_PIECE).hexdigest()
            server.kill()
            said = _until(server, "")
    assert (said.count("piece"), said.count(f"Uvicorn running on http://127.0.0.1:{port} (Press CTRL+C to quit)")) == (1, 1)
    assert (plugin.sent, plugin.went_away <= 1) == (2, True)


def _until(server, line):
    """What the server said up to this line, or to its end."""
    said = []
    while (text := server.stdout.readline().strip()) and text != line:
        said.append(text)
    return [*said, text]
