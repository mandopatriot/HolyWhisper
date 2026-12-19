"""Every file a real job writes to the temp folders is one the startup sweep knows.

The sweep removes only exact names (``modules/core/temp_sweep.py``), so a renamed temp file
would quietly outlive a crash. This runs real jobs, with vocal separation and with selective
isolation, while watching the service's temp folders through inotify (every create and rename,
so a file that lives a few milliseconds still counts), and checks every name that appears.

It needs the folders on the host: set ``REAL_ASR_TEMP_DIRS`` to a comma-separated list of the
host paths mounted at the service's ``WHISPER_TEMP_DIR``, ``model_cache/temp`` and
``/app/data/tmp``. Start the service with ``ENABLE_VOCAL_SEPARATION=true``.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import re
import select
import shutil
import struct
import subprocess
import threading
from pathlib import Path

import pytest

from tests.real_audio import matrix_support, service_client

pytestmark = [*matrix_support.REAL_ASR_MARKS, pytest.mark.smoke]

REPO_ROOT = Path(__file__).resolve().parents[2]
WATCHED = [path for path in os.environ.get("REAL_ASR_TEMP_DIRS", "").split(",") if path]
JOB_DIR = re.compile(r"job_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
CLIP = matrix_support.MATRIX_DIR / "core" / "en_core.flac"


def _sweep():
    """temp_sweep loaded from its file: it imports only the standard library, not the app."""
    spec = importlib.util.spec_from_file_location("_temp_sweep", REPO_ROOT / "modules" / "core" / "temp_sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_IN_CREATE, _IN_MOVED_TO, _IN_ISDIR, _IN_NONBLOCK = 0x100, 0x80, 0x40000000, 0o4000
_EVENT = struct.Struct("iIII")


def _inotify():
    """libc's inotify, or None off Linux (the watcher then only polls)."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc if hasattr(libc, "inotify_init1") else None
    except OSError:
        return None


class _Watcher(threading.Thread):
    """Records every path created or renamed into the watched folders, as inotify reports it (each
    new folder gets its own watch, then a listing for what landed before it), and lists every
    folder each 20 ms as a fallback."""

    def __init__(self, folders):
        super().__init__(daemon=True)
        self.folders = folders
        self.seen: set = set()
        self.done = threading.Event()
        self.libc = _inotify()
        self.fd = self.libc.inotify_init1(_IN_NONBLOCK) if self.libc else -1
        self.watches: dict = {}
        for folder in folders:
            self._watch(folder, folder)

    def _watch(self, folder: str, path: str) -> None:
        if self.fd >= 0:
            handle = self.libc.inotify_add_watch(self.fd, path.encode(), _IN_CREATE | _IN_MOVED_TO)
            if handle >= 0:
                self.watches[handle] = (folder, path)
        self._list(folder, path)

    def _list(self, folder: str, path: str) -> None:
        for root, dirs, files in os.walk(path):
            self.seen.update(os.path.relpath(os.path.join(root, name), folder) for name in (*dirs, *files))

    def _read_events(self) -> None:
        if self.fd < 0 or not select.select([self.fd], [], [], 0.02)[0]:
            return
        data, offset = os.read(self.fd, 1 << 16), 0
        while offset < len(data):
            handle, mask, _cookie, size = _EVENT.unpack_from(data, offset)
            start, offset = offset + _EVENT.size, offset + _EVENT.size + size
            name = data[start:offset].rstrip(b"\0").decode()
            folder, parent = self.watches.get(handle, (None, None))
            if folder is None or not name:
                continue
            path = os.path.join(parent, name)
            self.seen.add(os.path.relpath(path, folder))
            if mask & _IN_ISDIR:
                self._watch(folder, path)

    def run(self):
        while not self.done.is_set():
            self._read_events()
            for folder in self.folders:
                self._list(folder, folder)
            self.done.wait(0.0 if self.fd >= 0 else 0.02)
        if self.fd >= 0:
            os.close(self.fd)


def _unknown(paths, sweep) -> list:
    """Paths the sweep doesn't know. A top-level folder must be the app's (preprocessing/, a job
    folder); every file, at any depth, must match a sweep pattern, since UVR's outputs in
    preprocessing/ land at the top of model_cache/temp when the temp folder runs out of space."""
    folders = {os.path.dirname(path) for path in paths}
    unknown = []
    for path in sorted(paths):
        name = os.path.basename(path)
        # An app folder counts even when nothing inside was seen (UVR's preload folder is empty).
        if path in folders or (os.sep not in path and name in sweep.APP_SUBDIRS):
            known = os.sep in path or name in sweep.APP_SUBDIRS or JOB_DIR.fullmatch(name)
        else:
            known = sweep.is_app_file_name(name)
        if not known:
            unknown.append(path)
    return unknown


def _with_music(tmp_path: Path) -> Path:
    """The clip three times, a chord under the middle one only, so the sound tagger hears music
    in one stretch and selective isolation cuts and splices instead of isolating it whole."""
    out = tmp_path / "en_music.wav"
    chord = "aevalsrc=0.2*sin(2*PI*220*t)+0.2*sin(2*PI*277*t)+0.2*sin(2*PI*330*t):s=16000:d=60"
    graph = (
        "[0:a]aformat=sample_rates=16000:channel_layouts=mono,asplit=3[a][b][c];"
        "[b][1:a]amix=inputs=2:duration=first,aformat=sample_rates=16000:channel_layouts=mono[m];"
        "[a][m][c]concat=n=3:v=0:a=1"
    )
    command = ["ffmpeg", "-v", "error", "-y", "-i", str(CLIP), "-f", "lavfi", "-i", chord, "-filter_complex", graph, str(out)]
    subprocess.run(command, check=True, timeout=120)
    return out


@pytest.mark.skipif(not WATCHED, reason="set REAL_ASR_TEMP_DIRS to the host paths of the service's temp folders")
def test_every_temp_name_a_real_job_writes_is_known_to_the_sweep(service_ready, tmp_path):
    """Whole-file separation, then selective isolation: each name that appears matches a sweep pattern."""
    del service_ready
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is needed to lay music under the clip")
    music = _with_music(tmp_path)
    watcher = _Watcher(WATCHED)
    watcher.start()
    try:
        service_client.transcribe(CLIP)
        service_client.transcribe(music, {"selective_isolation": "0.05"})
    finally:
        watcher.done.set()
        watcher.join()
    assert any(_sweep().is_app_file_name(os.path.basename(path)) for path in watcher.seen), sorted(watcher.seen)
    print("temp paths seen:", sorted(watcher.seen))
    unknown = _unknown(watcher.seen, _sweep())
    assert not unknown, unknown
