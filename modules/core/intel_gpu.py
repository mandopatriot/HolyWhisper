"""An Intel GPU the host has but OpenVINO can't use, and what a request for it gets instead."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

_WARNING = (
    "This host has an Intel GPU, but OpenVINO can't use it, so the server runs without it. Intel graphics older than "
    "11th-generation Core aren't supported: use the cpu image. For newer ones, use the intel image and check that the container "
    "user can open /dev/dri/renderD* (the host's render group), then restart the container."
)
_state = {"unusable": False}


def listed_devices(core: Any) -> list[str]:
    """OpenVINO's device list. An empty one is no answer at all, since the CPU is always in it."""
    devices = core.available_devices
    if not devices:
        raise RuntimeError("OpenVINO lists no devices, not even the CPU")
    return devices


def set_unusable(unusable: bool) -> None:
    """Record what detection found, and warn when the GPU is there but can't be used."""
    _state["unusable"] = unusable
    if unusable:
        logger.warning(_WARNING)


def usable_device(requested: str, detected: str) -> str:
    """``requested``, or the detected device when it's AUTO or names a GPU OpenVINO can't use."""
    if requested == "AUTO" or (requested == "GPU" and _state["unusable"]):
        return detected
    return requested
