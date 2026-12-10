"""
Post-processing filters for transcription outputs.
"""

import logging
import re

from modules.core import config

logger = logging.getLogger(__name__)

# Everything but letters, digits and spaces, removed before two segments are compared as repeats.
_WORD_CHARS = re.compile(r"[^\w\s]")


def post_process_results(result, _audio_path=None):
    """Applies quality filters to the raw transcription output."""
    segments = _extract_segments_or_none(result)
    if segments is None:
        return result

    processed_segments = []
    for seg in segments:
        _filter_segment(seg, seg.get("text", "").strip())
        # A segment left without text is dropped, not kept with its times: every writer
        # turned it into an empty cue, which Bazarr saves and players show as a blank line.
        if seg.get("text", "").strip():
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

    This is the shape greedy decoding falls into when it loses the audio: "I'm sorry." fifteen
    times at one-second spacing, four times in one episode, and "you" eight times in a row on
    the film. The filter used to act only from the fifteenth copy, and then blanked the text
    rather than dropping it, so fourteen copies plus fourteen empty cues reached the subtitle.
    A run is collapsed to its first segment, times unchanged; shorter runs are left alone,
    because a doubled line ("No! No!", "Mater! Mater!") is ordinary dialogue. Texts are
    compared case- and punctuation-insensitively, so "I'm sorry." and "I'm sorry" are one run.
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
            logger.info("[Filter] Collapsed %d repeats of %r to one segment", run, segments[index].get("text", "").strip())
            kept.append(segments[index])
        else:
            kept.extend(segments[index:end])
        index = end
    return kept


def _repeat_key(seg) -> str:
    text = seg.get("text", "").strip()
    folded = " ".join(_WORD_CHARS.sub(" ", text.lower()).split())
    return folded or text


def _drop_segment_text(seg, msg: str, *args):
    seg["text"] = ""
    logger.debug(msg, *args)
