"""FASTER-WHISPER's word lead (``FW_WORD_LEAD_SEC``).

Kept out of config.py, which is at its module-length limit.
"""

import os

from modules.core import config_paths

#: Seconds added to every FASTER-WHISPER word time, for models other than large-v3-turbo.
FW_WORD_LEAD_SEC = config_paths.float_env("FW_WORD_LEAD_SEC", 0.15, minimum=0.0, maximum=0.5)
#: Set, FW_WORD_LEAD_SEC applies to every model, and 0 turns the correction off. Unset, each gets its own.
FW_WORD_LEAD_SET = bool(os.environ.get("FW_WORD_LEAD_SEC", "").strip())
#: large-v3-turbo's word lead.
FW_WORD_LEAD_TURBO_SEC = 0.08
