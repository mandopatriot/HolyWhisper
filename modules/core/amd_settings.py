"""Settings for AMD cards, which the server doesn't use since 2.2. A compose file may still have them."""

import os

_GONE = ("MAX_AMD_UNITS", "ROCM_PATH", "HIP_VISIBLE_DEVICES")
#: These stay, but not with an AMD card as their value.
_DEVICES = ("ASR_DEVICE", "DEVICE", "ASR_PREPROCESS_DEVICE")


def drop(boot_logger) -> None:
    """Take them out of the environment, so a device setting means AUTO again, and name them in one line.

    Worker processes start from this environment and run the same code. They find nothing and add no line.
    """
    found = _found()
    for name in found:
        del os.environ[name]
    if found:
        settings = ", ".join(f"{name}={value}" for name, value in found.items())
        boot_logger.warning("AMD cards aren't used since 2.2, so these settings do nothing: %s", settings)


def _found() -> dict[str, str]:
    gone = {name: value for name in _GONE if (value := os.environ.get(name))}
    return gone | {device: value for device in _DEVICES if _names_amd(value := os.environ.get(device, ""))}


def _names_amd(value: str) -> bool:
    value = value.strip().upper()
    return value.startswith("AMD") or value in ("ROCM", "DML", "DIRECTML")
