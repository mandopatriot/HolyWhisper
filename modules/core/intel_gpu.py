"""An Intel GPU or NPU the host has but OpenVINO can't use, and what a request for it gets instead."""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_WARNINGS = {
    "GPU": (
        "This host has an Intel GPU, but OpenVINO can't use it, so the server runs without it. Intel graphics older than "
        "11th-generation Core aren't supported: use the cpu image. For newer ones, use the intel image and check that the container "
        "user can open /dev/dri/renderD* (the host's render group), then restart the container."
    ),
    "NPU": (
        "The container has /dev/accel/accel0, but OpenVINO lists no NPU, so the server runs without it. For an Intel NPU, use the "
        "intel image and check that the container user can open the device, then restart the container."
    ),
}
_unusable: set[str] = set()


def listed_devices(core: Any) -> list[str]:
    """OpenVINO's device list. An empty one is no answer at all, since the CPU is always in it."""
    devices = core.available_devices
    if not devices:
        raise RuntimeError("OpenVINO lists no devices, not even the CPU")
    return devices


def has_npu_node(max_npu: int) -> bool:
    """Whether an NPU is wanted and a device node for one is there. It doesn't say whose device it is."""
    return max_npu > 0 and os.path.exists("/dev/accel/accel0")


def set_unusable(kind: str, unusable: bool) -> None:
    """Record what detection found for ``kind``, and warn when the device is there but can't be used."""
    _unusable.discard(kind)
    if unusable:
        _unusable.add(kind)
        logger.warning(_WARNINGS[kind])


def no_npu(max_npu: int) -> int:
    """How many NPUs an image without OpenVINO can use: none, also when the settings name one."""
    set_unusable("NPU", has_npu_node(max_npu))
    _unusable.add("NPU")  # without a node there's nothing to warn about, but a setting can still name one
    return 0


def usable_device(requested: str, detected: str) -> str:
    """``requested``, or the detected device when it's AUTO or names one OpenVINO can't use."""
    return detected if requested == "AUTO" or requested in _unusable else requested
