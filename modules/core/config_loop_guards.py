"""Settings for the decoder-loop guards in post-processing (``post_processing``).

Kept out of config.py, which is at its module-length limit.
"""

import logging
import os

from modules.core import config_paths

logger = logging.getLogger(__name__)

if os.environ.get("HALLUCINATION_SILENCE_THRESHOLD"):
    logger.warning("[Config] HALLUCINATION_SILENCE_THRESHOLD was removed in 2.2. It never dropped a line, no engine rates whole segments.")

#: Drop a segment whose text compresses more than this (len / zlib-compressed len, Whisper's
#: compression ratio). A decoder loop ("a, a, a, ..." 220 times) compresses 26-44 times; no
#: real line in the A380 test set went above 2.83 (a sound written ten times in a human caption),
#: and Whisper's own 2.4 would drop real chants, such as a name six times over (2.65). 0
#: turns the check off. A value between 0 and 2 would drop ordinary lines (plain text
#: compresses 1-2 times) and falls back to 4.0, like anything unusable.
_RATIO = config_paths.float_env("HALLUCINATION_COMPRESSION_RATIO", 4.0, minimum=0.0, maximum=100.0)
HALLUCINATION_COMPRESSION_RATIO = _RATIO if _RATIO == 0 or _RATIO >= 2.0 else 4.0
