"""Default subtitle layout for SRT/VTT requests that leave the layout to the server.

Kept out of config.py, which is at its module-length limit. Bazarr sends no
``max_line_width``, and the writers used to emit each decoder segment as one line however
long it was: one-line cues up to 178 characters, a quarter of all lines over 42, and 304
cues shorter than a second on one film, saved by Bazarr as they came. These values apply
only when the request sets no ``max_line_width``; a request that sets it gets exactly the
layout it asked for, as before.
"""

import logging
import os

from modules.core import config_paths

logger = logging.getLogger(__name__)


def _layout_words(raw: str):
    """``True`` or ``False`` when set so; ``None`` for ``auto`` (and anything else)."""
    return config_paths.switch_word(raw)


def _readability(raw: str) -> frozenset[str]:
    """The rules that are on: all of them when nothing is set or for ``on``, none for ``off``, else the ones named."""
    switch = config_paths.switch_word(raw) if raw.strip(" ,") else True
    if switch is None:
        return _named_rules(raw)
    return frozenset(READABILITY_RULES if switch else ())


def _named_rules(raw: str) -> frozenset[str]:
    """The rules a comma-separated list names; a name that isn't one is left out with a warning."""
    names = {name.strip().lower() for name in raw.split(",") if name.strip()}
    if unknown := sorted(names.difference(READABILITY_RULES)):
        logger.warning(
            "[Subtitles] SUBTITLE_READABILITY has no rule %s. It takes: %s, or off.", ", ".join(unknown), ", ".join(READABILITY_RULES)
        )
    return frozenset(names.intersection(READABILITY_RULES))


#: Lay out SRT/VTT for requests without ``max_line_width``. Off restores one cue per segment.
SUBTITLE_DEFAULT_LAYOUT = config_paths.bool_env("SUBTITLE_DEFAULT_LAYOUT", True)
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
#: Ask the engine for word timings when laying out, so cues are timed from the words: the
#: first cue starts at its first word (never before the segment, but for a first word that
#: faster-whisper put after a pause), the last keeps the segment's end, and split cues follow their
#: words. ``auto`` (the default) asks on INTEL-WHISPER with INTEL_WORD_TIMESTAMPS on, and on
#: FASTER-WHISPER outside hybrid mode, the measured cases: on four A380 titles,
#: starts more than 1 s off the human cue fell from 6.8% to 3.9% of cues (compact + 0.3: 7.1%
#: to 3.6%), with reading speed kept, for about 7% more decode time; on five CPU titles,
#: spoken lines kept rose from 2197 to 2246 of 2400 and lines in silence fell from 6 to 3.
#: ``true`` asks on every engine that can give words, ``false`` never asks.
#: Earlier (before the INTEL word-lead correction, and with the segment start kept) words
#: moved starts after a pause early, so this was off.
SUBTITLE_LAYOUT_WORDS = _layout_words(os.environ.get("SUBTITLE_LAYOUT_WORDS", "auto"))

#: Start a line that its engine timed late where the speech detector heard the voice (``pipeline/late_first_words.py``).
#: Only the lines the server lays out itself, on FASTER-WHISPER and INTEL-WHISPER, and only with word timings.
SUBTITLE_REPAIR_LATE_STARTS = config_paths.bool_env("SUBTITLE_REPAIR_LATE_STARTS", True)

#: Put a first word that FASTER-WHISPER left before a long silence back to the rest of its line (``pipeline/early_first_words.py``).
#: Only the lines the server lays out itself, and only with word timings.
SUBTITLE_REPAIR_EARLY_STARTS = config_paths.bool_env("SUBTITLE_REPAIR_EARLY_STARTS", True)

#: Mend "don' t", "isn'nt", "don´t" and a small "i" in English lines the server lays out itself (``short_forms.py``).
SUBTITLE_REPAIR_SHORT_FORMS = config_paths.bool_env("SUBTITLE_REPAIR_SHORT_FORMS", True)

#: The names ``SUBTITLE_READABILITY`` takes, each one rule of the default layout:
#: ``pauses`` keeps a cue up over a pause of at most 0.5 s before the next one;
#: ``hold`` holds a short cue a fifth past ``SUBTITLE_MIN_DURATION``, and every cue 0.3 s past its last word, where there is room;
#: ``fragments`` joins a cue left under 0.4 s with a longer next one;
#: ``phrases`` moves up to three words over a segment's end to the phrase they belong to, in English lines.
READABILITY_RULES = ("pauses", "hold", "fragments", "phrases")
#: Which of those rules are on: all of them, unless the setting names some of them or is ``off``.
SUBTITLE_READABILITY = _readability(os.environ.get("SUBTITLE_READABILITY", ""))

#: A minimum above the maximum would be silently capped by it; keep the pair consistent.
SUBTITLE_MIN_DURATION = min(SUBTITLE_MIN_DURATION, SUBTITLE_MAX_DURATION)
