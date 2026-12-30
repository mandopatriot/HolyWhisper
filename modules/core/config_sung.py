"""Settings for sung lines (``modules/inference/pipeline/sung_lines.py`` and the subtitle writers).

Kept out of config.py, which is at its module-length limit. The numbers behind the defaults
are in docs/TUNING.md ("Sung lines").
"""

import logging
import os

from modules.core import config_paths

logger = logging.getLogger(__name__)

AUTO, ALWAYS, NEVER = "auto", "always", "never"


def mode_from(value, default: str = AUTO) -> str:
    """``auto``, ``always`` or ``never`` from a setting or a request value, ``never`` for ``false`` too; anything else is ``default``."""
    text = "" if value is None else str(value).strip().lower()
    if config_paths.switch_word(text) is False:
        return NEVER
    if text in (AUTO, ALWAYS, NEVER):
        return text
    if text:
        logger.warning("[Sung] SUNG_LINES and a request's sung_lines accept auto, always or never; using %s.", default)
    return default


#: What happens to sung lines.
#:
#: - ``auto``: on a request that isolates vocals (``clean_audio=true`` or
#:   ``ENABLE_VOCAL_SEPARATION``) and is at least ``SUNG_LINES_MIN_AUDIO_SEC`` long, every sung
#:   line is kept and flagged. With
#:   ``SUNG_LINES_DROP_BACKGROUND``, a sung run in a voice that also speaks in the file is kept
#:   as scene singing and a run in a voice that never speaks is dropped as a background song
#:   (the speech and short-run guards keep some of its lines, unflagged).
#:   A request that does not isolate is left as it is, at no cost.
#: - ``always``: every sung line is kept and flagged, on any request. Only the sound tagger
#:   runs.
#: - ``never``: nothing is flagged or dropped.
SUNG_LINES = mode_from(os.environ.get("SUNG_LINES"))

#: Under ``auto``, drop sung runs whose voice matches none of the file's dialogue speakers, as
#: background songs. Off by default: on held-out musicals a character's singing voice often
#: doesn't match their speaking voice, and the rule dropped the songs (film AJ: 265 of 290
#: sung lines dropped, 19 kept as scene singing), while no match bar kept those and still
#: dropped soundtrack songs (docs/TUNING.md). Off, ``auto`` marks every sung line and drops
#: none, and the voice model isn't needed.
SUNG_LINES_DROP_BACKGROUND = config_paths.bool_env("SUNG_LINES_DROP_BACKGROUND", False)

#: Write a segment flagged ``sung`` between music notes in SRT, VTT, TXT and TSV output
#: ("\u266a La la la \u266a"), as subtitles mark lyrics. JSON keeps the plain text and the flag
#: either way. On eight titles, 84% of the marks the rule would write were on lines a human
#: subtitle also marks as sung (a children's show whose characters talk in rhythm over music
#: was the weakest, 75%); off writes sung lines like any other.
SUNG_LINES_MARKS = config_paths.bool_env("SUNG_LINES_MARKS", True)

#: A segment is sung when the tagger's Singing stands at or above this against Speech:
#: log10((singing + 0.001) / (speech + 0.001)). Lower finds more sung lines and flags more
#: spoken ones.
SUNG_LINES_RATIO = config_paths.float_env("SUNG_LINES_RATIO", -0.75, minimum=-3.0, maximum=3.0)
#: A sung run is scene singing when its voice is at least this close (cosine) to a dialogue
#: speaker. Higher drops more background songs and more scene singing.
SUNG_LINES_MATCH = config_paths.float_env("SUNG_LINES_MATCH", 0.35, minimum=0.0, maximum=1.0)
#: A segment with at least this Speech probability is never dropped: somebody talking over a
#: background song. 1 turns this guard off, so every segment of a background run is dropped.
SUNG_LINES_KEEP_SPEECH = config_paths.float_env("SUNG_LINES_KEEP_SPEECH", 0.15, minimum=0.0, maximum=1.0)
#: A sung run with less sung time than this (seconds, the lengths of its segments added up)
#: is never dropped: when its voice matches no speaker it is kept as ordinary lines,
#: unmarked. The voice match needs audio to judge by, and the runs it got wrong were short
#: ones: a spoken "Aww." or "Mm-hmm." over music that the tagger heard as singing. A
#: soundtrack song is a long run. 0 turns this off. Measured in docs/TUNING.md.
SUNG_LINES_MIN_RUN_SEC = config_paths.float_env("SUNG_LINES_MIN_RUN_SEC", 6.0, minimum=0.0, maximum=600.0)
#: In a run of sung-marked lines with less sung time than this, a line keeps its music notes only
#: when its Singing/Speech ratio is at least SUNG_LINES_MARK_SHORT_RATIO; otherwise it stays an
#: ordinary line. Shouts over music were the wrong notes (a shouted name in film D). 0 turns it off.
#: Measured in docs/TUNING.md (sung lines, short runs).
SUNG_LINES_MARK_SHORT_RUN_SEC = config_paths.float_env("SUNG_LINES_MARK_SHORT_RUN_SEC", 10.0, minimum=0.0, maximum=600.0)
SUNG_LINES_MARK_SHORT_RATIO = config_paths.float_env("SUNG_LINES_MARK_SHORT_RATIO", 0.0, minimum=-3.0, maximum=3.0)
#: Recover sung lines the speech mask hides: on a request ``auto`` acts on, the sound tagger
#: runs before the decode, and every second where it hears singing (Singing at or above
#: ``SUNG_LINES_RATIO`` against Speech, and Singing at least this) is decoded although the
#: speech VAD left it out. Silero reads much singing on a vocal stem as non-speech, so whole
#: songs never reached the decoder. Only INTEL-WHISPER and FASTER-WHISPER take the seconds, and
#: only where their speech VAD masks the audio (extra_speech). 0 turns this off. Measured in
#: docs/TUNING.md.
SUNG_LINES_RECOVER = config_paths.float_env("SUNG_LINES_RECOVER", 0.1, minimum=0.0, maximum=1.0)
#: Recover dialogue the speech mask hides, on the same requests: every stretch of at least a second
#: where the tagger hears Speech at least this on the mix is decoded too. Silero on the vocal stem
#: drops shouted and quiet talk (#136). 0 turns this off, and is the default: on the Arc A380
#: (INTEL-WHISPER, compact mode) 0.3 brought the lines back but put spoken-style text over silence on
#: ten titles from 33 to 74 lines, with more lines starting over 5 s early (2.0.1 check).
SUNG_LINES_RECOVER_SPEECH = config_paths.float_env("SUNG_LINES_RECOVER_SPEECH", 0.0, minimum=0.0, maximum=1.0)
#: ``auto`` leaves shorter audio alone: a clip or one piece of a file has too little dialogue
#: to know the speakers by, and a client that sends a file in pieces gets each piece judged
#: without the others.
SUNG_LINES_MIN_AUDIO_SEC = config_paths.float_env("SUNG_LINES_MIN_AUDIO_SEC", 600.0, minimum=0.0, maximum=86400.0)


def _tagger_step(name: str) -> float:
    """1.0 or 0.5 seconds; anything else is 1.0, with a warning."""
    value = config_paths.float_env(name, 1.0, minimum=0.5, maximum=1.0)
    if value not in (0.5, 1.0):
        logger.warning("[Config] %s=%s is not 0.5 or 1.0; using 1.0.", name, value)
        return 1.0
    return value


#: How often the sound tagger reads a 2 s window: every second, or every half second. The
#: half-second step doubles the tagger's time (about 70 seconds per hour of audio on one
#: core, against 35) and kept 579 of 582 scene-singing lines where the one-second step kept
#: 573; it told sung from spoken no better.
SUNG_LINES_TAGGER_STEP_SEC = _tagger_step("SUNG_LINES_TAGGER_STEP_SEC")
#: Run the tagger at the same time as vocal isolation, when that runs on a GPU or an NPU. Off, it runs
#: after it, for a computer that can't take the graphics card and the processor at full load together.
SUNG_LINES_TAGGER_DURING_ISOLATION = config_paths.bool_env("SUNG_LINES_TAGGER_DURING_ISOLATION", True)
