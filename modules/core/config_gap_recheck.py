"""GAP_RECHECK: decode speech again where the first pass wrote nothing (runtime/gap_recheck).

Off by default while it is measured (docs/TUNING.md, "Gap re-check"). Split out of ``config``
to keep that module inside the project's module-length limit.
"""

from __future__ import annotations

import os

from modules.core import config_paths

#: Look for speech in the gaps between the decoded segments and decode it again (``true``).
GAP_RECHECK = os.environ.get("GAP_RECHECK", "false").strip().lower() in ("1", "true", "yes", "on")
#: The shortest gap (s) between segments, or before the first and after the last, that is checked.
GAP_RECHECK_MIN_SEC = config_paths.float_env("GAP_RECHECK_MIN_SEC", 0.5, minimum=0.1, maximum=30.0)
#: Silero's speech threshold for the pre-screen, looser than the decode's (0.3).
GAP_RECHECK_VAD_THRESHOLD = config_paths.float_env("GAP_RECHECK_VAD_THRESHOLD", 0.25, minimum=0.05, maximum=0.95)
#: Seconds of Silero speech a gap needs before it is decoded.
GAP_RECHECK_MIN_SPEECH_SEC = config_paths.float_env("GAP_RECHECK_MIN_SPEECH_SEC", 0.3, minimum=0.0, maximum=30.0)
#: The sound tagger's mean Speech probability a gap needs (0 skips the tagger, and its sung check).
GAP_RECHECK_MIN_SPEECH_TAG = config_paths.float_env("GAP_RECHECK_MIN_SPEECH_TAG", 0.1, minimum=0.0, maximum=1.0)
#: Seconds of context decoded on each side of a gap.
GAP_RECHECK_PAD_SEC = config_paths.float_env("GAP_RECHECK_PAD_SEC", 0.25, minimum=0.0, maximum=2.0)
#: MEASUREMENT ONLY: a local JSON-lines file that gets every decoded gap's features and text, for the
#: offline threshold sweep. Empty (the default) writes nothing; transcript text never goes to the log.
GAP_RECHECK_DUMP = os.environ.get("GAP_RECHECK_DUMP", "").strip()
