"""faster-whisper's speech padding (``VAD_SPEECH_PAD_MS``), for ``faster_whisper_engine``.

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
