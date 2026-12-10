"""
Post-processing filters for transcription outputs.
"""

import logging
import re

from modules.core import config, subtitles

logger = logging.getLogger(__name__)

# Everything but letters, digits and spaces, removed before two segments are compared as repeats
# ("hello-world" and "helloworld", "I'm" and "Im" compare equal).
_WORD_CHARS = re.compile(r"[^\w\s]")


def post_process_results(result, _audio_path=None):
    """Applies quality filters to the raw transcription output."""
    segments = _extract_segments_or_none(result)
    if segments is None:
        return result

    processed_segments = []
    for seg in segments:
        _filter_segment(seg, seg.get("text", "").strip())
        # A segment left without text, or with punctuation only, is dropped, not kept with its
        # times: every writer turned it into an empty cue, which Bazarr saves as it comes.
        if subtitles.has_spoken_text(seg.get("text")):
            processed_segments.append(seg)

    dropped = len(segments) - len(processed_segments)
    if dropped:
        logger.info("[Filter] Dropped %d segment(s) left without text", dropped)
    result["segments"] = _collapse_repeated_runs(processed_segments)
    return result


def _extract_segments_or_none(result):
    if not result or "segments" not in result:
        return None
    segments = result["segments"]
    if not segments:
        return None
    return segments


def _filter_segment(seg, text):
    prob = seg.get("probability", 1.0)
    if _is_low_confidence(prob):
        _drop_segment_text(seg, "[Filter] Dropped segment due to low confidence (%.2f)", prob)
        return

    if _contains_hallucination_phrase(text):
        _drop_segment_text(seg, "[Filter] Dropped segment containing hallucination phrase")


def _is_low_confidence(prob: float) -> bool:
    return prob < config.HALLUCINATION_SILENCE_THRESHOLD


def _contains_hallucination_phrase(text: str) -> bool:
    lowered = text.lower()
    return any(phrase.lower() in lowered for phrase in config.HALLUCINATION_PHRASES)


def _collapse_repeated_runs(segments):
    """Keep only the first of ``HALLUCINATION_REPETITION_THRESHOLD`` or more identical segments in a row.

    Texts are compared ignoring case and punctuation. The first segment keeps its own times;
    shorter runs are left alone. At the default of 3 a doubled line ("No! No!") survives and a
    tripled one collapses; the threshold is clamped to at least 2, which collapses doubled
    lines too.
    """
    threshold = max(2, int(config.HALLUCINATION_REPETITION_THRESHOLD))
    kept = []
    index = 0
    while index < len(segments):
        key = _repeat_key(segments[index])
        end = index + 1
        while end < len(segments) and _repeat_key(segments[end]) == key:
            end += 1
        run = end - index
        if run >= threshold:
            # The count only: transcript text stays out of the service log.
            logger.info("[Filter] Collapsed a run of %d identical segments to one", run)
            kept.append(segments[index])
        else:
            kept.extend(segments[index:end])
        index = end
    return kept


def _repeat_key(seg) -> str:
    text = seg.get("text", "").strip()
    folded = " ".join(_WORD_CHARS.sub("", text.lower()).split())
    return folded or text


def _drop_segment_text(seg, msg: str, *args):
    seg["text"] = ""
    logger.debug(msg, *args)
