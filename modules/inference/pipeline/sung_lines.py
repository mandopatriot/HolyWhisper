"""SUNG_LINES: keep what a character sings in the scene, drop the soundtrack's songs.

Runs on the decoded segments, before post-processing. The sound tagger reads the original
audio and says which segments are sung; on a request that isolated vocals, the voice
embedder reads the stem and ``sung_rule`` decides, run by run, whether a singer is one of
the file's dialogue speakers. Kept sung segments get ``sung: true`` (and ``scene: true``
when the voice matched), which the subtitle writers turn into music notes; background-song
segments are dropped in ``auto``.

``auto`` acts only where it can know the speakers: the request isolated vocals, and the
audio is at least ``SUNG_LINES_MIN_AUDIO_SEC`` long. Anything else -- a plain request, a
clip, one piece of a file sent in pieces -- is returned as decoded, with nothing decoded
again and no model loaded (a short isolated request costs one duration probe).
A request may name its own mode with ``sung_lines=auto|always|never``.

A failure here never fails the transcription: the segments are returned as decoded.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

from modules.core import config_sung, utils
from modules.inference.pipeline import sound_tagger, sung_models, sung_rule, vad, voice_embedder

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)
_RATE = 16000


def apply(segments: list, mix_path: Optional[str], stem_path: Optional[str], pause: Optional[Callable[[], Any]] = None) -> list:
    """``segments`` with sung lines flagged and, in ``auto``, background songs dropped.

    ``mix_path`` is the request's audio and ``stem_path`` what was decoded: the vocal stem
    when the request isolated vocals, else the same file. ``pause`` is the request's
    preemption check, called while the tagger works through the audio.
    """
    voices_from = _voices_from(mix_path, stem_path)
    if not segments or voices_from is None:
        return segments
    try:
        return _apply(segments, (mix_path, voices_from or None), pause)
    except _ANY_EXCEPTION as exc:
        logger.warning("[Sung] Sung lines left as decoded: %s: %s", type(exc).__name__, exc)
        return segments


def _voices_from(mix_path: Optional[str], stem_path: Optional[str]) -> Optional[str]:
    """None when this request is left alone; else the stem to take voices from ("" in ``always``: none)."""
    mode = requested_mode()
    isolated = stem_path not in (None, "", mix_path)
    if not mix_path or not _acts(mode, isolated):
        return None
    return stem_path if mode == config_sung.AUTO else ""


def _acts(mode: str, isolated: bool) -> bool:
    """``always`` on any request; ``auto`` only where there is a vocal stem to take voices from."""
    return mode == config_sung.ALWAYS or (mode == config_sung.AUTO and isolated)


def requested_mode() -> str:
    """The request's ``sung_lines``, else the SUNG_LINES setting."""
    request = getattr(utils.THREAD_CONTEXT, "request_json", None) or {}
    return config_sung.mode_from(request.get("sung_lines"), config_sung.SUNG_LINES)


def _apply(segments: list, paths: tuple, pause: Optional[Callable[[], Any]]) -> list:
    mix_path, stem_path = paths
    started = time.monotonic()
    mix = _audio_to_judge(mix_path, checked=bool(stem_path))
    if mix is None:
        return segments
    step_sec = config_sung.SUNG_LINES_TAGGER_STEP_SEC
    tags = sound_tagger.segment_tags(sound_tagger.tags(mix, sung_models.tagger_weights(), pause, step_sec), segments, step_sec)
    del mix
    limits = _limits()
    # Nothing sung, nothing to judge: the stem is not decoded and the voice model is not loaded.
    voices = _voices(stem_path, segments, pause) if _any_sung(tags, limits) else None
    verdicts = sung_rule.verdicts(segments, tags, voices, limits)
    logger.info(
        "[Sung] %d of %d segments sung: %d scene singing, %d background dropped, %d unjudged (%.1f s)",
        len(verdicts) - verdicts.count(None),
        len(segments),
        verdicts.count(sung_rule.SCENE),
        verdicts.count(sung_rule.BACKGROUND),
        verdicts.count(sung_rule.SUNG),
        time.monotonic() - started,
    )
    return [_flagged(segment, verdict) for segment, verdict in zip(segments, verdicts) if verdict != sung_rule.BACKGROUND]


def _audio_to_judge(mix_path: str, checked: bool) -> Any:
    """The request's audio, decoded; None when ``auto`` (``checked``) leaves audio this short alone.

    The length is probed first, so a short request costs no decode. A probe that could not
    read the duration answers 0, and then the decoded length decides.
    """
    if not checked:
        return vad.decode_audio(mix_path)
    if _probed_too_short(mix_path):
        return None
    mix = vad.decode_audio(mix_path)
    return None if _too_short(len(mix) / _RATE) else mix


def _probed_too_short(mix_path: str) -> bool:
    probed = utils.get_audio_duration(mix_path)
    return probed > 0 and _too_short(probed)


def _too_short(seconds: float) -> bool:
    """Whether ``auto`` leaves audio of this length alone."""
    if seconds >= config_sung.SUNG_LINES_MIN_AUDIO_SEC:
        return False
    logger.info("[Sung] %.0f s of audio is too short to know the speakers by; sung lines left as decoded.", seconds)
    return True


def _any_sung(tags: Any, limits: sung_rule.Thresholds) -> bool:
    return bool((sung_rule.sung_ratio(tags) >= limits.ratio).any())


def _voices(stem_path: Optional[str], segments: list, pause: Optional[Callable[[], Any]]) -> Any:
    """Each segment's voice from the vocal stem, or None when there is no stem to judge by."""
    if not stem_path:
        return None
    return voice_embedder.embed(vad.decode_audio(stem_path), segments, sung_models.voice_session(), pause)


def _limits() -> sung_rule.Thresholds:
    return sung_rule.Thresholds(
        ratio=config_sung.SUNG_LINES_RATIO,
        match=config_sung.SUNG_LINES_MATCH,
        keep_speech=config_sung.SUNG_LINES_KEEP_SPEECH,
        min_run_sec=config_sung.SUNG_LINES_MIN_RUN_SEC,
    )


def _flagged(segment: Any, verdict: Optional[str]) -> Any:
    """The segment, with ``sung`` when it is sung and ``scene`` when its voice matched a speaker."""
    if verdict is None:
        return segment
    flags = {"sung": True, "scene": True} if verdict == sung_rule.SCENE else {"sung": True}
    return {**segment, **flags}
