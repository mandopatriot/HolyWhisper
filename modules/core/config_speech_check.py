"""Settings for the post-decode speech check (``modules/inference/pipeline/speech_check.py``).

Kept out of config.py, which is at its module-length limit.
"""

import os

from modules.core import config_paths

#: Drop a stock-phrase segment ("you", "Thank you.", "I'm sorry.") that has no Silero speech
#: under it. Off restores the transcript as decoded.
SPEECH_CHECK = os.environ.get("SPEECH_CHECK", "true").strip().lower() in ("true", "1", "yes")
#: How far either side of a segment speech may lie and still count as under it.
SPEECH_CHECK_PAD_SEC = config_paths.float_env("SPEECH_CHECK_PAD_SEC", 0.3, minimum=0.0, maximum=5.0)
