"""A stop while the server is still starting. In a container it's process 1, and that ignores a signal without a handler."""

import os
import signal
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def test_a_stop_during_the_imports_ends_the_start(tmp_path):
    """Exit code 0 comes from the handler. Without one the signal ends a normal process with -15, and process 1 not at all."""
    (tmp_path / "fastapi.py").write_text("import time\nprint('importing', flush=True)\ntime.sleep(30)\n", encoding="utf-8")
    env = os.environ | {"PYTHONPATH": str(tmp_path)}
    with subprocess.Popen([sys.executable, "holywhisper.py"], cwd=_ROOT, env=env, stdout=subprocess.PIPE, text=True) as server:
        assert server.stdout is not None
        assert server.stdout.readline() == "importing\n"
        server.send_signal(signal.SIGTERM)
        assert server.wait(10) == 0
