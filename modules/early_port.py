"""OPEN_PORT_FIRST: the server's port opens before its libraries load, which takes most of the start.

A client that asks meanwhile waits for its answer. Without this it is refused, and Bazarr gives up after three tries in 12 seconds.
This runs before everything else, so it imports nothing of the server's: ``modules.core`` alone would load most of it.
"""

import os
import socket

PORT = 9000


def open_port() -> list[socket.socket] | None:
    """The open port for uvicorn to take over. None lets uvicorn open it, which also reports one that is in use."""
    if os.environ.get("OPEN_PORT_FIRST", "").strip().lower() not in ("true", "1", "yes", "on"):
        return None
    host = os.environ.get("HOST") or ""
    try:
        return [socket.create_server((host, PORT), family=socket.AF_INET6 if ":" in host else socket.AF_INET, backlog=2048)]
    except OSError:
        return None
