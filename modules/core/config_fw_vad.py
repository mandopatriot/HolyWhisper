"""faster-whisper's speech padding (``VAD_SPEECH_PAD_MS``), for every ``vad_parameters`` dict a decode gets.

Kept out of config.py, which is at its module-length limit.
"""

import os
from typing import Optional


def speech_pad_ms() -> Optional[int]:
    """``VAD_SPEECH_PAD_MS`` when it is set to a whole number of 0 or more, else None.

    None leaves faster-whisper's own default (400 ms). ``config.VAD_SPEECH_PAD_MS`` defaults to
    500 for INTEL-WHISPER's segment timing; passing that default to faster-whisper as well would
    change every faster-whisper transcript, so only an explicit value reaches it.
    """
    raw = os.environ.get("VAD_SPEECH_PAD_MS", "").strip()
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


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
