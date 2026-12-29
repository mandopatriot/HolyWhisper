"""MAX_UPLOAD_GB and MAX_AUDIO_HOURS: what the server takes at most. 0 switches a limit off.

Kept out of config.py, which is at its module-length limit.
"""

from modules.core import config_paths

#: The size of one upload in GB of 1,000,000,000 bytes.
MAX_UPLOAD_GB = config_paths.float_env("MAX_UPLOAD_GB", 50.0, minimum=0.0)
#: The length of the audio in hours, for an upload and for a file the server reads itself.
MAX_AUDIO_HOURS = config_paths.float_env("MAX_AUDIO_HOURS", 72.0, minimum=0.0, maximum=1_000_000.0)  # FFmpeg refuses 1e10


def ffmpeg_end() -> list[str]:
    """FFmpeg's flags that end a conversion one second behind the limit. What a file says about its length can be wrong."""
    return ["-t", f"{MAX_AUDIO_HOURS * 3600 + 1:.0f}"] if MAX_AUDIO_HOURS else []
