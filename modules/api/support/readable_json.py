"""JSON answers for text from the disk.

Linux allows file names that aren't valid UTF-8. Python keeps their odd bytes as half characters.
"""

import json
from typing import Any

from fastapi.responses import JSONResponse


def readable(text: str) -> str:
    """``text`` with a question mark for each half character, which UTF-8 has no form for."""
    return text.encode("utf-8", "replace").decode("utf-8")


class ReadableJSONResponse(JSONResponse):
    """A JSON answer in which such a name shows a question mark, instead of an error for the whole page."""

    def render(self, content: Any) -> bytes:
        """The answer's bytes."""
        return json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8", "replace")
