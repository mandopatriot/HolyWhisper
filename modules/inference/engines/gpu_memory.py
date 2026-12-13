"""How much GPU memory this process holds, from the kernel's DRM fdinfo.

Every open DRM device file has a /proc/<pid>/fdinfo entry. With the i915 and xe drivers it
lists the memory the client behind it holds, per memory region:
``drm-total-<region>: <amount> <unit>`` (``local0``, ``system0``, ``vram0``, ``gtt``, ...).
Several file descriptors can share one client, so clients are counted once by
``drm-client-id``. This is the same figure intel_gpu_top shows as a client's MEM.

Used by the INTEL-WHISPER worker to report, after each request, what it holds on the GPU:
with word timestamps, OpenVINO GenAI keeps the memory it needed for the longest token run
decoded in one window and never releases it (openvinotoolkit/openvino.genai#5263), so a
long-running worker climbs to the largest input it has seen; on a 6 GB A380 it spilled into
system memory and decoding slowed severalfold. The worker is recycled between requests once a
reading reaches its limit and has grown at least 256 MiB above the lowest reading since load
(worker_recycle). Unless INTEL_WORKER_GPU_MEM_LIMIT_MB sets it, that limit is sized from the
card's own memory as OpenVINO reports it (device_total_mb).
"""

from __future__ import annotations

import functools
import importlib
import os
from typing import Optional

FDINFO_DIR = "/proc/self/fdinfo"

_UNIT_BYTES = {"": 1, "b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3}

#: Broad on purpose: a driver or plugin that cannot answer only means the card is unknown.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


@functools.lru_cache(maxsize=8)
def device_total_mb(device: Optional[str]) -> Optional[float]:
    """MiB of memory OpenVINO reports for GPU ``device`` (GPU_DEVICE_TOTAL_MEM_SIZE), or None.

    None for any device that is not an OpenVINO GPU (CPU, NPU, a CPU fallback) and whenever the
    property cannot be read. Cached per device: the card does not change while the worker runs.
    """
    if not device or not str(device).upper().startswith("GPU"):
        return None
    try:
        size = importlib.import_module("openvino").Core().get_property(str(device), "GPU_DEVICE_TOTAL_MEM_SIZE")
        return round(int(size) / 1024**2, 1)
    except _ANY_EXCEPTION:
        return None


@functools.lru_cache(maxsize=8)
def device_is_integrated(device: Optional[str]) -> bool:
    """True when OpenVINO reports GPU ``device`` as integrated (DEVICE_TYPE), False otherwise.

    An integrated GPU (UHD, Iris Xe, Meteor Lake Arc) reports a share of system RAM as its
    total memory, often 8-30 GB, so that figure says nothing about when to recycle the worker.
    False whenever the property cannot be read.
    """
    if not device or not str(device).upper().startswith("GPU"):
        return False
    try:
        kind = importlib.import_module("openvino").Core().get_property(str(device), "DEVICE_TYPE")
    except _ANY_EXCEPTION:
        return False
    return "INTEGRATED" in str(kind).upper()


def own_gpu_memory_mb(fdinfo_dir: str = FDINFO_DIR) -> Optional[float]:
    """MiB of GPU memory held by this process's DRM clients, or None when none can be read."""
    clients: dict[str, int] = {}
    for name in _entries(fdinfo_dir):
        client = _client_total(os.path.join(fdinfo_dir, name))
        if client is not None:
            clients[client[0]] = client[1]
    if not clients:
        return None
    return round(sum(clients.values()) / 1024**2, 1)


def _entries(fdinfo_dir: str) -> list[str]:
    try:
        return os.listdir(fdinfo_dir)
    except OSError:
        return []


def _client_total(path: str) -> Optional[tuple[str, int]]:
    """``(client id, bytes)`` for one DRM fdinfo entry, or None for any other file."""
    fields = _fields(path)
    if "drm-driver" not in fields:
        return None
    total = sum(_bytes(value) for key, value in fields.items() if key.startswith("drm-total-"))
    return fields.get("drm-client-id", path), total


def _fields(path: str) -> dict[str, str]:
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return {}
    return dict(_pair(line) for line in lines if ":" in line)


def _pair(line: str) -> tuple[str, str]:
    key, _, value = line.partition(":")
    return key.strip(), value.strip()


def _bytes(value: str) -> int:
    """``"3145728 KiB"`` -> bytes; an unparsable value counts as nothing."""
    number, _, unit = value.partition(" ")
    try:
        return int(number) * _UNIT_BYTES.get(unit.strip().lower(), 0)
    except ValueError:
        return 0
