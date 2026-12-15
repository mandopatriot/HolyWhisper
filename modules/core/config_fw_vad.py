"""faster-whisper's speech padding (``VAD_SPEECH_PAD_MS``), for every ``vad_parameters`` dict a decode gets.

Kept out of config.py, which is at its module-length limit.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def speech_pad_ms() -> Optional[int]:
    """``VAD_SPEECH_PAD_MS`` when it is set to a whole number of 0 or more, else None (a bad value warns).

    config.VAD_SPEECH_PAD_MS reads it through here too, so a bad value no longer stops startup.

    None leaves faster-whisper's own default (400 ms). ``config.VAD_SPEECH_PAD_MS`` defaults to
    500 for INTEL-WHISPER's segment timing; passing that default to faster-whisper as well would
    change every faster-whisper transcript, so only an explicit value reaches it.
    """
    raw = os.environ.get("VAD_SPEECH_PAD_MS", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value >= 0:
        return value
    logger.warning("[Config] VAD_SPEECH_PAD_MS=%s is not a whole number of 0 or more; ignoring it.", raw)
    return None


#: Speech padding passed to faster-whisper's VAD, or None for faster-whisper's own 400 ms.
FW_SPEECH_PAD_MS = speech_pad_ms()


def with_speech_pad(vad_parameters: dict) -> dict:
    """``vad_parameters`` plus ``speech_pad_ms`` when VAD_SPEECH_PAD_MS is set; unchanged otherwise.

    Every caller that builds faster-whisper's ``vad_parameters`` goes through this: the engine's
    default, the request's decode options (which replace the engine's) and each gap's decode.
    INTEL-WHISPER reads the same nested value, which equals VAD_SPEECH_PAD_MS when it is set.
    """
    if FW_SPEECH_PAD_MS is None:
        return vad_parameters
    return {**vad_parameters, "speech_pad_ms": FW_SPEECH_PAD_MS}
