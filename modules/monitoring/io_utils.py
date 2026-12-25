"""Shared monitoring I/O helpers."""

import json
from typing import Any, Optional


def load_json_list_file(path: str) -> Optional[list[Any]]:
    """Load a JSON list from disk, returning None when missing or invalid. A broken byte costs its own character only."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            # Python writes a number that JSON has no form for, such as NaN, and reads it back. No browser does. A control
            # character in a text costs nothing either (strict=False).
            loaded = json.load(f, parse_constant=lambda _: None, strict=False)
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, list):
        return None
    return loaded
