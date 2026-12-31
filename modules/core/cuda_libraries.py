"""Whether this image can use an NVIDIA card at all.

The driver shows a card in every image that is given one. But only the ``nvidia``, ``nvidia-intel`` and ``full`` images have
cuBLAS, and CTranslate2 opens it as late as the first decode. So the model loaded, and then every request on the card failed.
"""

import ctypes
import logging
import os

logger = logging.getLogger(__name__)

#: CTranslate2 opens one of them by its name, the one it was built with.
_NAMES = ("libcublas.so.12", "libcublas.so.13")
_ADVICE = "Use the nvidia, nvidia-intel or latest image for the card, or set MAX_CUDA_UNITS=0."


def missing() -> bool:
    """Whether the card has to stay out, because the image has no cuBLAS. The log says so.

    Only a library that isn't there counts. If it can't be opened for another reason, the card stays, as it always did.
    """
    problems = [_problem(name) for name in _NAMES]
    if None in problems:
        return False
    if not all(_not_there(*asked) for asked in zip(_NAMES, problems)):
        logger.warning("[Config] Looking for the NVIDIA card's libraries failed, the card is used all the same: %s", "; ".join(problems))
        return False
    _tell()
    return True


def _problem(name: str) -> str | None:
    """Why the library can't be opened, None when it can. It's looked for as CTranslate2 will do it."""
    try:
        ctypes.CDLL(name)
    except OSError as exc:
        return str(exc)
    return None


def _not_there(name: str, problem: str) -> bool:
    """The loader names the file it didn't find: this one, or another one that a library here needs."""
    return problem.startswith(f"{name}:") and "No such file" in problem


def _tell() -> None:
    asked = (os.environ.get("ASR_DEVICE") or "").strip()
    if asked.upper().startswith(("CUDA", "NVIDIA")):
        logger.error("[Config] ASR_DEVICE=%s doesn't work here: this image can't use an NVIDIA card (no %s). %s", asked, _NAMES[0], _ADVICE)
        return
    logger.warning("[Config] There is an NVIDIA card, but this image can't use one (no %s). %s", _NAMES[0], _ADVICE)
