"""Inside a built image: a real audio-separator merge that runs out of space is retried, and frees its file.

Run by check_uvr_export_failure.sh with a tiny tmpfs at /t. The unit tests mock audio-separator, so
only this sees its real wrapping: AudioExportError, a RuntimeError with the ENOSPC as its cause. A
version bump that changes that shape fails here instead of losing isolation on long films again.
"""

import importlib
import os
import subprocess
import sys
import types

# First: importing the app puts ONNX Runtime (/app/libs) where audio-separator's import finds it.
from modules.inference.pipeline.preprocessing import helpers


def _held(folder):
    """Open handles on deleted files under ``folder``."""
    held = []
    for fd in os.listdir("/proc/self/fd"):
        target = os.readlink(f"/proc/self/fd/{fd}") if os.path.islink(f"/proc/self/fd/{fd}") else ""
        if target.startswith(folder) and target.endswith("(deleted)"):
            held.append(target)
    return held


def _chunks(folder):
    """Three seconds of 44.1 kHz stereo silence, about 530 KB: more than /t holds."""
    paths = []
    for index in range(3):
        path = os.path.join(folder, f"chunk_{index}_(Vocals).wav")
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", "1"]
        subprocess.run([*command, "-c:a", "pcm_s16le", "-y", path], check=True)
        paths.append(path)
    return paths


class _MergingSeparator:
    """Stands in for audio-separator's Separator at the point that failed: merging the chunk stems."""

    output_dir = "/t"
    chunk_duration = None
    model_instance = types.SimpleNamespace()

    def __init__(self, chunks):
        self._chunks = chunks

    def _separate_file(self, _path):
        """The per-file step the app's chunk-progress patch wraps; separate() below doesn't call it."""
        return []

    def separate(self, _audio_path):
        """Merge the chunk stems into /t, the folder too small for the result."""
        chunker = importlib.import_module("audio_separator.separator.audio_chunking").AudioChunker(60, helpers.logger)
        return [chunker.merge_chunks(self._chunks, "/t/tmpabcdefgh_(Vocals).wav")]


def main():
    """0 when the merge's ENOSPC is taken for out of space and its file is released, else 1 with the reason."""
    chunks = _chunks("/w")
    sep = _MergingSeparator(chunks[1:])
    try:
        stems, error = helpers.__dict__["_try_separate_candidate"](sep, chunks[0], "/t")
    except RuntimeError as exc:
        print(f"FAIL: the merge's failure wasn't taken for ENOSPC, so nothing would retry it: {exc!r}")
        return 1
    if stems is not None or error is None:
        print("FAIL: the merge into the full tmpfs didn't fail; the check proves nothing")
        return 1
    held = _held("/t")
    if held:
        print(f"FAIL: the failed merge still holds {held} open after the retry path ran")
        return 1
    print(f"UVR export check passed: {type(error).__name__} from {type(error.__cause__).__name__} is retried, and no handle is left open.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
