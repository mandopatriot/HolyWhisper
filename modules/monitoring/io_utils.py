"""Shared monitoring I/O helpers."""

import json
from typing import Any, Optional


def load_json_list_file(path: str) -> Optional[list[Any]]:
    """Load a JSON list from disk, returning None when missing or invalid. A broken byte costs its own character only."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            loaded = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, list):
        return None
    return loaded
