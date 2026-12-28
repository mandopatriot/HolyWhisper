"""Dropping stock-phrase hallucinations that have no speech under them.

Whisper fills audio it cannot hear with a handful of phrases: "you", "Thank you.",
"I'm sorry.", "Thanks for watching". On the INTEL-WHISPER path the silence between lines is
zeroed by the VAD mask, and that is exactly where the A380 run put them: "you" at the end of
30-second windows in quiet stretches, "Thank you." over a 30-second pause, "I'm sorry." in
loops. The phrase filter cannot simply drop them everywhere, because people say all of them.

So a segment is dropped only when both hold: its whole text is one of those phrases, and
Silero finds no speech within ``SPEECH_CHECK_PAD_SEC`` of it. Measured against Parakeet and
the human subtitle on the A380 runs, with repeats collapsed first. In the service the check
runs before the post-processing collapse, so a run of a stock phrase with no speech under it
is removed whole rather than collapsed to one copy first; the counts below are per segment
after the collapse:

    rule                                   show A removed      film D removed
                                           invented / real     invented / real
    no speech under it                     15 / 6              26 / 64
    no speech, and stock phrase or <=2 w   15 / 1              25 / 23
    no speech, and stock phrase (this)     13 / 0              24 / 9
    stock phrase anywhere                  13 / 1              26 / 23

Silero misses shouts over a film score, which is why "no speech" alone costs real lines.
The 9 on film D are lone "you"s within half a second of a Parakeet word, likely invented too.

Outros ("Please subscribe", in any listed language: ``post_processing.is_outro``) follow the same
rule. They also go when Silero finds no speech in the whole file, where the phrases above stay.

The VAD pass is cheap next to the decode (about 4 s for a 37-minute episode on 4 cores), and
is skipped when no segment is a stock phrase.
"""

import logging
import re
from typing import Callable

from modules.core import config_speech_check
from modules.inference.pipeline import post_processing, vad
from modules.inference.runtime import vad_threshold

logger = logging.getLogger(__name__)

#: Whole-segment texts Whisper invents over silence, lowercased with punctuation removed.
STOCK_PHRASES = frozenset(
    {
        "you",
        "thank you",
        "thank you so much",
        "thank you very much",
        "thanks",
        "thanks for watching",
        "thank you for watching",
        "for watching",
        "bye",
        "bye bye",
        "goodbye",
        "oh",
        "hmm",
        "um",
        "uh",
        "so",
        "okay",
        "im sorry",
        "be right back",
        "to be continued",
        "music",
        "applause",
    }
)
_APOSTROPHES = re.compile(r"['\u2019]")
_NOT_WORD = re.compile(r"[^\w\s]")


def drop_unspoken_stock_phrases(segments: list, audio_path: str) -> list:
    """``segments`` without the stock-phrase ones that have no speech under them."""
    if not config_speech_check.SPEECH_CHECK or not any(_is_suspect(seg) for seg in segments):
        return segments
    regions = vad.get_speech_timestamps_from_path(audio_path, vad_threshold.current(), min_silence_duration_ms=500, speech_pad_ms=0)
    # No speech at all is indistinguishable from a VAD failure here; keep all but the outros.
    return _without_unspoken(segments, regions, _is_suspect if regions else post_processing.is_outro)


def _is_suspect(segment: dict) -> bool:
    return is_stock_phrase(segment) or post_processing.is_outro(segment)


def _without_unspoken(segments: list, regions: list, suspect: Callable[[dict], bool]) -> list:
    kept = [seg for seg in segments if not suspect(seg) or _has_speech(seg, regions)]
    if len(kept) < len(segments):
        logger.info("[Filter] Dropped %d stock-phrase segment(s) with no speech under them", len(segments) - len(kept))
    return kept


def is_stock_phrase(segment: dict) -> bool:
    """Whether the segment's whole text, ignoring case and punctuation, is one of ``STOCK_PHRASES``."""
    text = str(segment.get("text") or "")
    folded = _NOT_WORD.sub(" ", _APOSTROPHES.sub("", text.lower()))
    return " ".join(folded.split()) in STOCK_PHRASES


def _has_speech(segment: dict, regions: list) -> bool:
    start = float(segment.get("start") or 0.0)
    end = float(segment.get("end") or start)
    pad = config_speech_check.SPEECH_CHECK_PAD_SEC
    return any(region["start"] < end + pad and region["end"] > start - pad for region in regions)
