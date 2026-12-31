"""Keeps a window's text when faster-whisper can't time its words.

The library reads word times out of the model's alignment. When there is nothing in it, that is an IndexError, and the whole
film failed over one window. The one cause we know is left out before (fw_last_frame). This is for those we don't know: the
window keeps its text and its segments' times, only its words have none. One line in the log for each request says so.
"""

from __future__ import annotations

import functools
import logging
import weakref
from typing import Any

logger = logging.getLogger(__name__)


def bear(library_model: Any) -> None:
    """Have faster-whisper's model class go on without such words. On the class, and once, as fw_last_frame does it."""
    found = getattr(library_model, "find_alignment", None)
    if found is None or hasattr(found, "__wrapped__"):
        return
    told: weakref.WeakSet = weakref.WeakSet()  # the tokenizers of the requests it was said for: each request makes its own

    @functools.wraps(found)
    def _find_alignment(self: Any, tokenizer: Any, text_tokens: list, *args: Any, **kwargs: Any) -> list:
        try:
            return found(self, tokenizer, text_tokens, *args, **kwargs)
        except IndexError as exc:
            if tokenizer not in told:
                told.add(tokenizer)
                logger.warning("[FasterWhisper] No word times for a part of this file (%s). Its text and its line times stay.", exc)
            return [[] for _ in text_tokens]

    library_model.find_alignment = _find_alignment
