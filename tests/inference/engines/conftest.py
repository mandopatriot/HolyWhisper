"""Engine tests: FASTER-WHISPER's lowercase-stream re-decode off unless a test turns it on.

FW_FLAT_REDECODE is on by default, and it wraps faster-whisper's segments in a generator that
re-decodes from the audio file. Tests of the engine's other behaviour use model doubles that
return placeholder results and no real file; the re-decode's own tests (test_fw_flat_redecode)
turn it on explicitly.
"""

import pytest

from modules.core import config_intel


@pytest.fixture(autouse=True)
def _fw_flat_redecode_off(monkeypatch):
    """Off by default here; a test may set it back on."""
    monkeypatch.setattr(config_intel, "FW_FLAT_REDECODE", False)
