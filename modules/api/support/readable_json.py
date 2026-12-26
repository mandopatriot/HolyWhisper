"""JSON answers for text from the disk and numbers from an engine.

Linux allows file names that aren't valid UTF-8. Python keeps their odd bytes as half characters. A card that computes
wrong can give NaN, which JSON has no form for.
"""

import json
from typing import Any

from fastapi.responses import JSONResponse


def readable(text: str) -> str:
    """``text`` with a question mark for each half character, which UTF-8 has no form for."""
    return text.encode("utf-8", "replace").decode("utf-8")


class ReadableJSONResponse(JSONResponse):
    """A JSON answer in which such a name shows a question mark and such a number is null, instead of an error for all of it."""

    def render(self, content: Any) -> bytes:
        """The answer's bytes."""
        try:
            return _as_bytes(content)
        except ValueError:
            return _as_bytes(json.loads(json.dumps(content), parse_constant=lambda _: None))


def _as_bytes(content: Any) -> bytes:
    return json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8", "replace")
