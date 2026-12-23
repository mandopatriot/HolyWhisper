"""SHORT_REQUESTS_FIRST: short transcriptions go ahead of the films that wait (scheduler/ordering).

Kept out of config.py, which is at its module-length limit.
"""

import logging
import os

from modules.core import config_paths

logger = logging.getLogger(__name__)

#: ``off`` serves everything as it came, ``queue`` lets short requests go ahead.
SHORT_REQUESTS_FIRST = os.environ.get("SHORT_REQUESTS_FIRST", "").strip().lower() or "off"
if SHORT_REQUESTS_FIRST not in ("off", "queue"):
    logger.warning("[Config] SHORT_REQUESTS_FIRST=%r is not one of off, queue; using off.", SHORT_REQUESTS_FIRST)
    SHORT_REQUESTS_FIRST = "off"
#: The longest audio (s) that counts as short. A subtitle client's pieces of 120 s arrive up to 0.14 s longer.
SHORT_REQUEST_MAX_SEC = config_paths.float_env("SHORT_REQUEST_MAX_SEC", 130.0, minimum=1.0, maximum=600.0)
