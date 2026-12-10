"""Default subtitle layout for SRT/VTT requests that leave the layout to the server.

Kept out of config.py, which is at its module-length limit. Bazarr sends no
``max_line_width``, and the writers used to emit each decoder segment as one line however
long it was: one-line cues up to 178 characters, a quarter of all lines over 42, and 304
cues shorter than a second on one film, saved by Bazarr as they came. These values apply
only when the request sets no ``max_line_width``; a request that sets it gets exactly the
layout it asked for, as before.
"""

import os

from modules.core import config_paths


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("true", "1", "yes")


#: Lay out SRT/VTT for requests without ``max_line_width``. Off restores one cue per segment.
SUBTITLE_DEFAULT_LAYOUT = _flag("SUBTITLE_DEFAULT_LAYOUT", "true")
#: Characters per line: the common broadcast and streaming limit (Netflix, BBC: 42).
SUBTITLE_MAX_LINE_WIDTH = int(config_paths.float_env("SUBTITLE_MAX_LINE_WIDTH", 42, minimum=10, maximum=200))
#: Lines per cue. Text that does not fit is moved to a new cue, never cut off.
SUBTITLE_MAX_LINES = int(config_paths.float_env("SUBTITLE_MAX_LINES", 2, minimum=1, maximum=4))
#: A cue is held on screen at least this long, when the gap to the next cue allows.
SUBTITLE_MIN_DURATION = config_paths.float_env("SUBTITLE_MIN_DURATION", 1.0, minimum=0.0, maximum=5.0)
#: Reading speed ceiling in characters per second; a faster cue is held longer, gap allowing.
SUBTITLE_MAX_CPS = config_paths.float_env("SUBTITLE_MAX_CPS", 20.0, minimum=5.0, maximum=60.0)
#: Longest a cue stays on screen, and the most word-timed speech one cue may cover.
SUBTITLE_MAX_DURATION = config_paths.float_env("SUBTITLE_MAX_DURATION", 5.0, minimum=1.0, maximum=60.0)
#: Gap left between one cue's end and the next one's start: two frames at 24 fps (84 ms), so
#: a player shows a change of cue rather than one block that changes text.
SUBTITLE_MIN_GAP = config_paths.float_env("SUBTITLE_MIN_GAP", 0.084, minimum=0.0, maximum=1.0)
#: Ask the engine for word timings when laying out, so a split segment's cues are timed from
#: its words rather than from their share of the characters. Off by default: on the A380
#: (INTEL-WHISPER, Cars) it moved cue starts after a pause early (104 more than 0.3 s early,
#: against 61 without), because DTW word times run about 0.2 s early, and added 5-8% decode
#: time, for nearly the same readability. A client that wants words asks for them itself.
SUBTITLE_LAYOUT_WORDS = _flag("SUBTITLE_LAYOUT_WORDS", "false")

#: A minimum above the maximum would be silently capped by it; keep the pair consistent.
SUBTITLE_MIN_DURATION = min(SUBTITLE_MIN_DURATION, SUBTITLE_MAX_DURATION)
