"""GAP_RECHECK: decode speech again where the first pass wrote nothing (off by default).

The gap filler (gap_filling) treats every span the decoder was handed as covered, even when
nothing came back from it, because its looser scan invented "Thank you very much." in pauses.
So speech the decoder skipped inside its own spans is never looked at again, and most of the
spoken lines the CPU and A380 runs lose against the human subtitles sit in exactly those gaps.
This looks at them, with its own guards against invented text instead of the coverage rule:

1. **Candidates:** every gap of GAP_RECHECK_MIN_SEC or more between the decoded segments
   (and before the first, after the last).
2. **Pre-screen,** no decoding: Silero speech in the gap at GAP_RECHECK_VAD_THRESHOLD, at least
   GAP_RECHECK_MIN_SPEECH_SEC of it; then the sung-lines sound tagger over the gap: Speech at
   least GAP_RECHECK_MIN_SPEECH_TAG, and not sung (the sung-lines Singing/Speech rule).
3. **Packed decode:** the gaps that pass, with GAP_RECHECK_PAD_SEC of context each side, joined
   into clips of up to 30 s (gap_recheck_pack), each decoded once as the first pass was (its
   language, task and prompt) with no VAD, the same way on every engine.
4. **Accept** per gap (gap_recheck_accept): inside the gap, no loop, no stock phrase with no
   speech under it, no echo of a neighbouring line or the prompt, plausible words per second.
5. **Merge:** kept segments, clipped to their gap, join the transcript before the gap filler,
   post-processing, the speech check and sung lines, which treat them like any other segment.

A file decoded per language (several language runs) isn't re-checked yet: each gap would need
its run's language and task.

The log gets counts and each gap's verdict, never its text. With GAP_RECHECK_DUMP set, every
decoded gap's features and text go to that local file for the offline threshold sweep.
Diarized requests are skipped, as the gap filler skips them: their speaker numbers come from
one pass over the whole file.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import tempfile

import numpy as np

from modules.core import config, config_gap_recheck, config_sung
from modules.inference.pipeline import sound_tagger, sung_models, sung_rule, vad
from modules.inference.runtime import gap_recheck_accept, gap_recheck_pack
from modules.inference.runtime.model_segment_processing import consume_transcription_segments

logger = logging.getLogger(__name__)

_ERRORS = (RuntimeError, ValueError, ImportError, OSError, EOFError, KeyError)


def apply(model, processed_path: str, segments: list, info, *, options: dict, consume: dict) -> list:
    """``segments`` with the re-checked gaps' kept text added, sorted; unchanged when off or diarized."""
    if not _wanted(consume):
        return segments
    audio = _audio(processed_path)
    if audio is None:
        return segments
    gaps = candidates(segments, len(audio) / gap_recheck_pack.RATE)
    screened = _screen(audio, gaps)
    request = _request(options, info, consume)
    kept, verdicts = _judge(screened, _decode_all(model, audio, screened, request), request["prompt"])
    _log_summary(len(gaps), len(screened), verdicts)
    _dump(processed_path, screened, verdicts)
    return sorted(segments + kept, key=lambda seg: (float(seg["start"]), float(seg["end"])))


def _wanted(consume: dict) -> bool:
    return config_gap_recheck.GAP_RECHECK and not consume.get("diarize")


def _audio(processed_path: str):
    """The file's 16 kHz samples, or None (logged) when they can't be read."""
    try:
        return np.asarray(vad.decode_audio(processed_path), dtype=np.float32)
    except _ERRORS as exc:
        logger.warning("[GapRecheck] Could not read the audio; skipped: %s", exc)
        return None


def _request(options: dict, info, consume: dict) -> dict:
    """What every clip's decode is told: the first pass's language, task and prompt, word timestamps, and its context."""
    return {
        "language": options.get("language") or getattr(info, "language", None),
        "task": options.get("task") or consume.get("task", "transcribe"),
        "prompt": options.get("initial_prompt"),
        "word_timestamps": bool(options.get("word_timestamps")),
        "consume": consume,
    }


def candidates(segments: list, duration: float) -> list:
    """Gaps of GAP_RECHECK_MIN_SEC or more, each with the texts of the lines on either side."""
    gaps, last_end, last_text = [], 0.0, ""
    for seg in sorted(segments, key=lambda s: float(s["start"])):
        _add_gap(gaps, (last_end, float(seg["start"])), (last_text, _text(seg)))
        if float(seg["end"]) >= last_end:
            last_end, last_text = float(seg["end"]), _text(seg)
    _add_gap(gaps, (last_end, duration), (last_text, ""))
    return gaps


def _add_gap(gaps: list, span: tuple, neighbours: tuple) -> None:
    if span[1] - span[0] >= config_gap_recheck.GAP_RECHECK_MIN_SEC:
        gaps.append({"start": span[0], "end": span[1], "before": neighbours[0], "after": neighbours[1]})


def _text(seg: dict) -> str:
    return str(seg.get("text") or "")


def _screen(audio: np.ndarray, gaps: list) -> list:
    """The gaps with enough Silero speech, then (when the tagger is on) speech-like and not sung."""
    if not gaps:
        return []
    speech = vad.get_speech_timestamps(
        audio,
        threshold=config_gap_recheck.GAP_RECHECK_VAD_THRESHOLD,
        min_silence_duration_ms=config.VAD_MIN_SILENCE_DURATION_MS,
        speech_pad_ms=0,
    )
    voiced = _voiced(gaps, speech)
    if config_gap_recheck.GAP_RECHECK_MIN_SPEECH_TAG <= 0:
        return voiced
    return [gap for gap in voiced if _tag(audio, gap)]


def _voiced(gaps: list, speech: list) -> list:
    """The gaps with at least GAP_RECHECK_MIN_SPEECH_SEC of Silero speech; each gap notes its seconds."""
    for gap in gaps:
        gap["speech_sec"] = _speech_seconds(gap, speech)
        gap["speech"] = _speech_near(gap, speech)
    return [gap for gap in gaps if gap["speech_sec"] >= config_gap_recheck.GAP_RECHECK_MIN_SPEECH_SEC]


def _speech_near(gap: dict, speech: list) -> list:
    """Silero's ``(start, end)`` regions reaching into the gap or its context pad."""
    pad = config_gap_recheck.GAP_RECHECK_PAD_SEC
    return [(r["start"], r["end"]) for r in speech if r["end"] > gap["start"] - pad and r["start"] < gap["end"] + pad]


def _speech_seconds(gap: dict, speech: list) -> float:
    return round(sum(max(0.0, min(r["end"], gap["end"]) - max(r["start"], gap["start"])) for r in speech), 2)


def _tag(audio: np.ndarray, gap: dict) -> bool:
    """Tag the gap (sound tagger); whether it reads as speech and not as singing. True when the tagger can't load or run."""
    first, last = int(gap["start"] * gap_recheck_pack.RATE), int(gap["end"] * gap_recheck_pack.RATE)
    try:
        steps = sound_tagger.tags(audio[first:last], sung_models.tagger_weights())
    except _ERRORS as exc:
        logger.warning("[GapRecheck] Sound tagger unavailable; Silero alone decides: %s", exc)
        return True
    speech, singing = (float(v) for v in steps.mean(axis=0)) if len(steps) else (0.0, 0.0)
    gap["tag_speech"], gap["tag_ratio"] = round(speech, 3), round(float(sung_rule.sung_ratio(np.array([[speech, singing]]))[0]), 2)
    return speech >= config_gap_recheck.GAP_RECHECK_MIN_SPEECH_TAG and gap["tag_ratio"] < config_sung.SUNG_LINES_RATIO


def _decode_all(model, audio: np.ndarray, gaps: list, request: dict) -> dict:
    """``{gap index: [segments]}``, decoding the gaps in packed clips."""
    found = collections.defaultdict(list)
    spans = [(gap["start"], gap["end"]) for gap in gaps]
    for clip in gap_recheck_pack.plan(spans, config_gap_recheck.GAP_RECHECK_PAD_SEC, len(audio) / gap_recheck_pack.RATE):
        request["consume"].get("preemption_check", _never_pauses)()
        for index, segment in _decode_clip(model, clip, audio, request):
            found[index].append(segment)
    return found


def _judge(gaps: list, found: dict, prompt) -> tuple:
    """The kept segments (clipped to their gap), and each gap's ``(verdict, segments)``."""
    kept, verdicts = [], []
    for index, gap in enumerate(gaps):
        decoded = found.get(index, [])
        span = (gap["start"], gap["end"])
        verdict = gap_recheck_accept.verdict(decoded, span, (gap["before"], gap["after"], prompt), gap.get("speech", []))
        verdicts.append((verdict, decoded))
        logger.debug("[GapRecheck] %.1f-%.1fs: %s", gap["start"], gap["end"], verdict)
        kept.extend(gap_recheck_pack.clipped(decoded, span) if verdict == gap_recheck_accept.KEPT else [])
    return kept, verdicts


def _decode_clip(model, clip: list, audio: np.ndarray, request: dict) -> list:
    """``(gap index, segment in file time)`` for every segment decoded from one packed clip."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=os.path.abspath(config.get_temp_dir())) as tmp:
        path = tmp.name
    try:
        gap_recheck_pack.write_wav(path, gap_recheck_pack.samples(clip, audio))
        decoded = _transcribe(model, path, request)
    except _ERRORS as exc:
        logger.warning("[GapRecheck] A packed clip of %d gap piece(s) failed to decode: %s", len(clip), exc)
        return []
    finally:
        _remove_quietly(path)
    return _in_file_time(decoded, clip)


def _transcribe(model, path: str, request: dict) -> list:
    """Decode one clip file in the request's language with no VAD, as segment dicts."""
    segments, info = model.transcribe(
        path,
        language=request["language"],
        task=request["task"],
        beam_size=config.DEFAULT_BEAM_SIZE,
        initial_prompt=request["prompt"],
        vad_filter=False,
        word_timestamps=request["word_timestamps"],
    )
    return consume_transcription_segments(
        segments,
        info,
        request["task"],
        diarize=False,
        min_speakers=None,
        max_speakers=None,
        hf_token=None,
        unit_id=request["consume"].get("unit_id"),
        processed_path=path,
        preemption_check=_never_pauses,
    )


def _in_file_time(decoded: list, clip: list) -> list:
    """The decoded segments with text, moved to file time; those in a join's silence or left empty drop out."""
    mapped = [gap_recheck_pack.to_file_time(seg, clip) for seg in decoded if _text(seg).strip()]
    return [item for item in mapped if _has_time(item)]


def _has_time(item) -> bool:
    return item is not None and item[1]["end"] > item[1]["start"]


def _never_pauses() -> None:
    """A clip is at most 30 s and consumed whole; the preemption check runs between clips."""


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _log_summary(total: int, screened: int, verdicts: list) -> None:
    counts = collections.Counter(verdict for verdict, _ in verdicts)
    rejected = ", ".join(f"{name} {n}" for name, n in sorted(counts.items()) if name != gap_recheck_accept.KEPT)
    logger.info(
        "[GapRecheck] %d gap(s) of %.1f s or more, %d past the pre-screen, %d kept%s.",
        total,
        config_gap_recheck.GAP_RECHECK_MIN_SEC,
        screened,
        counts.get(gap_recheck_accept.KEPT, 0),
        f" (not kept: {rejected})" if rejected else "",
    )


def _dump(processed_path: str, gaps: list, verdicts: list) -> None:
    """MEASUREMENT ONLY: every decoded gap's features, verdict and text, to GAP_RECHECK_DUMP."""
    if not config_gap_recheck.GAP_RECHECK_DUMP:
        return
    fields = ("start", "end", "speech_sec", "tag_speech", "tag_ratio", "before", "after")
    try:
        with open(config_gap_recheck.GAP_RECHECK_DUMP, "a", encoding="utf-8") as out:
            for gap, (verdict, decoded) in zip(gaps, verdicts):
                row = {"file": os.path.basename(processed_path), "verdict": verdict, "segments": decoded}
                out.write(json.dumps(row | {key: gap.get(key) for key in fields}, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("[GapRecheck] Could not write the dump: %s", exc)
