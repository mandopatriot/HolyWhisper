"""
Whisper Pro ASR Test Suite
"""

import atexit
import os
import shutil
import tempfile

# Imported before tests/conftest.py, so before anything imports the service's config: the
# suite's logs and state go to a temporary folder, not to /app/data or ./model_cache/.state.
# Environment, not attributes, so a test that reloads config resolves the same folder.
# tests/conftest.py keeps the original values to check that no test writes the real log folder.
# OV_CACHE_DIR too: its default (./model_cache) holds the persistent temp folder, which config
# creates on import, so without it every run made model_cache/temp in the checkout.
_REDIRECTED = ("WHISPER_PERSISTENT_DIR", "WHISPER_STATE_DIR", "WHISPER_LOG_DIR", "OV_CACHE_DIR")
ORIGINAL_ENV = {name: os.environ.get(name) for name in _REDIRECTED}
SUITE_STATE_DIR = tempfile.mkdtemp(prefix="whisper-tests-state-")
for _name in _REDIRECTED:
    os.environ[_name] = os.path.join(SUITE_STATE_DIR, "model_cache") if _name == "OV_CACHE_DIR" else SUITE_STATE_DIR
atexit.register(shutil.rmtree, SUITE_STATE_DIR, ignore_errors=True)
