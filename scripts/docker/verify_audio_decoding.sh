#!/bin/bash
# faster-whisper decodes every upload it gets as a file with PyAV (the "av" package) and takes any
# version of it. av 19 dropped an argument that faster-whisper 1.2.1 passes, so each of those requests
# failed, while the test suite stayed green: its image has a stand-in for faster-whisper. So decode a
# short real file with the installed packages, and fail the build if that doesn't work.
set -euo pipefail
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import math
import struct
import sys
import tempfile
import wave
from importlib.metadata import version

from faster_whisper.audio import decode_audio

RATE = 44100  # not the 16 kHz the engines take, so it has to be resampled as well
tone = [int(16000 * math.sin(2 * math.pi * 440 * n / RATE)) for n in range(RATE)]
with tempfile.NamedTemporaryFile(suffix=".wav") as file:
    with wave.open(file.name, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(struct.pack(f"<{RATE}h", *tone))
    audio = decode_audio(file.name, sampling_rate=16000)
loudest = float(abs(audio).max())
if abs(len(audio) - 16000) > 200 or not 0.4 < loudest < 0.6:
    sys.exit(f"one second of a 440 Hz tone came back as {len(audio)} samples, the loudest {loudest:.2f} (16000 and 0.49 expected)")
print(f"verify_audio_decoding: faster-whisper decodes a file with av {version('av')}")
PY
