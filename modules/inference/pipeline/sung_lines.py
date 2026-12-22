"""SUNG_LINES: flag sung lines, and optionally drop the soundtrack's songs.

Runs on the decoded segments, before post-processing. The sound tagger reads the original
audio and says which segments are sung. Sung segments get ``sung: true``, which the subtitle
writers turn into music notes. For an ``auto`` request that isolated vocals, with
``SUNG_LINES_DROP_BACKGROUND`` on, the voice embedder also reads the stem and ``sung_rule``
decides, run by run, whether a singer is one of the file's dialogue speakers: a matched run
gets ``scene: true``, and an unmatched one is dropped as a background song, except the lines
its speech and short-run guards keep as ordinary ones. ``always`` uses the tagger only.

``auto`` acts only where it can know the speakers: the request isolated vocals, and the
audio is at least ``SUNG_LINES_MIN_AUDIO_SEC`` long. Anything else -- a plain request, a
clip, one piece of a file sent in pieces -- is returned as decoded, with nothing decoded
again and no model loaded (a short isolated request costs one duration probe).
A request may name its own mode with ``sung_lines=auto|always|never``.

``SUNG_LINES_RECOVER``: where ``auto`` acts, :func:`prepare` runs the tagger before the decode
instead of after it, and the seconds it hears as singing are decoded although the speech VAD
left them out (``extra_speech``); :func:`apply` then reuses the same tags.
``SUNG_LINES_RECOVER_SPEECH`` adds the stretches where it hears speech the same way.

A failure here never fails the transcription: the segments are returned as decoded.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from modules.core import config_sung, engine_registry, utils
from modules.inference.engines import extra_speech
from modules.inference.pipeline import early_tagging, selective_isolation, sound_tagger, sung_models, sung_rule, vad, voice_embedder

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)
_RATE = 16000
_MIN_SPEECH_SEC = 1.0  # shorter Speech stretches from the tagger are not handed on
_SPEECH_PAD_SEC = 0.5  # each side: whole shouted lines, not 1 s fragments the decoder runs together (#136)

#: Engines whose speech mask takes extra regions (extra_speech).
_RECOVERING_ENGINES = frozenset({engine_registry.ENGINE_INTEL_WHISPER, engine_registry.ENGINE_FASTER_WHISPER})


#: Around a whole request: stops a tagger :func:`tag_early` started if the request ends without its tags.
early_tags = early_tagging.scope


@dataclass
class Prepared:
    """What :func:`prepare` found before the decode: the tagger's steps, and the sung seconds to decode.

    ``short`` says ``prepare`` already found the audio too short for ``auto``, so :func:`apply`
    doesn't probe it a second time.
    """

    steps: Any = None
    regions: list = field(default_factory=list)
    short: bool = False

    def decode_options(self, model: Any) -> dict:
        """The transcribe kwargs that hand the sung seconds to ``model``'s mask, or ``{}``."""
        if not self.regions or getattr(model, "engine_type", "") not in _RECOVERING_ENGINES:
            return {}
        return {extra_speech.KEY: self.regions}


def tag_early(mix_path: str, model: Any, preprocessor: Any, pause_pending: Callable[[], bool]) -> None:
    """Start the tagger while ``preprocessor`` isolates ``mix_path``, where :func:`prepare` will want the tags.

    Not when isolation runs on the CPU, where the two would share its cores, not with selective
    isolation, which tags the audio itself first, and not with the setting off.
    """
    if not config_sung.SUNG_LINES_TAGGER_DURING_ISOLATION:
        return
    isolates_elsewhere = str(getattr(preprocessor, "device_type", "CPU")).upper() != "CPU"
    if isolates_elsewhere and _wants_tags(model) and selective_isolation.threshold() <= 0:
        early_tagging.start(mix_path, lambda pause: _tagged(mix_path, True, pause), pause_pending)


def _wants_tags(model: Any) -> bool:
    return _recovering() and _takes_regions(model) and requested_mode() == config_sung.AUTO


def prepare(mix_path: Optional[str], stem_path: Optional[str], pause: Optional[Callable[[], Any]] = None, model: Any = None) -> Prepared:
    """Before the decode: the tagger's steps and the sung seconds, where ``auto`` acts and recovery is on.

    Anything else -- ``SUNG_LINES_RECOVER=0``, another mode, a request that didn't isolate, an
    engine that can't take the sung seconds (``model``), short audio, a failure -- is an empty
    :class:`Prepared`, and :func:`apply` tags after the decode as it always did, so nothing
    delays the start of decoding there.
    """
    if not _recovering() or not _voices_from(mix_path, stem_path) or not _takes_regions(model):
        early_tagging.stop()  # isolation failed or was skipped: nothing here wants the tags
        return Prepared()
    try:
        return _prepared(mix_path, pause)
    except _ANY_EXCEPTION as exc:
        logger.warning("[Sung] Sung lines not recovered: %s: %s", type(exc).__name__, exc)
        return Prepared()


def _recovering() -> bool:
    return config_sung.SUNG_LINES_RECOVER > 0 or config_sung.SUNG_LINES_RECOVER_SPEECH > 0


def _takes_regions(model: Any) -> bool:
    """No model given (callers that only want the tags), or an engine that decodes the sung seconds."""
    return model is None or getattr(model, "engine_type", "") in _RECOVERING_ENGINES


def _prepared(mix_path: str, pause: Optional[Callable[[], Any]]) -> Prepared:
    started = time.monotonic()
    steps = _steps(mix_path, True, pause)
    if steps is None:
        return Prepared(short=True)
    step_sec, floor = config_sung.SUNG_LINES_TAGGER_STEP_SEC, config_sung.SUNG_LINES_RECOVER
    sung = sung_seconds(steps, config_sung.SUNG_LINES_RATIO, floor, step_sec) if floor > 0 else []
    regions = extra_speech.joined(sung, speech_seconds(steps, config_sung.SUNG_LINES_RECOVER_SPEECH, step_sec))
    logger.info(
        "[Sung] Sung seconds and tagged speech for the speech mask: %d stretches, %.0f s (%.1f s)",
        len(regions),
        sum(r["end"] - r["start"] for r in regions),
        time.monotonic() - started,
    )
    return Prepared(steps, regions)


def sung_seconds(steps: Any, ratio: float, floor: float, step_sec: float) -> list:
    """The steps where Singing stands at ``ratio`` or more against Speech and is at least ``floor``, joined into spans."""
    steps = np.asarray(steps, dtype=np.float64).reshape(-1, 2)
    return _spans(np.flatnonzero((sung_rule.sung_ratio(steps) >= ratio) & (steps[:, 1] >= floor)), step_sec)


def speech_seconds(steps: Any, floor: float, step_sec: float) -> list:
    """The stretches of at least a second where Speech is at least ``floor``, padded and joined; none when ``floor`` is 0."""
    if floor <= 0:
        return []
    steps = np.asarray(steps, dtype=np.float64).reshape(-1, 2)
    spans = [span for span in _spans(np.flatnonzero(steps[:, 0] >= floor), step_sec) if span["end"] - span["start"] >= _MIN_SPEECH_SEC]
    return extra_speech.padded(spans, _SPEECH_PAD_SEC, len(steps) * step_sec)


def _spans(picked: Any, step_sec: float) -> list:
    """The picked step indices as joined ``{"start", "end"}`` spans in seconds."""
    spans: list = []
    for k in picked:
        start = round(float(k) * step_sec, 3)
        if spans and spans[-1]["end"] >= start:
            spans[-1]["end"] = round(float(k + 1) * step_sec, 3)
        else:
            spans.append({"start": start, "end": round(float(k + 1) * step_sec, 3)})
    return spans


def apply(
    segments: list,
    mix_path: Optional[str],
    stem_path: Optional[str],
    pause: Optional[Callable[[], Any]] = None,
    prepared: Optional[Prepared] = None,
) -> list:
    """``segments`` with sung lines flagged and, with SUNG_LINES_DROP_BACKGROUND in ``auto``, background songs dropped.

    ``mix_path`` is the request's audio and ``stem_path`` what was decoded: the vocal stem
    when the request isolated vocals, else the same file. ``pause`` is the request's
    preemption check, called while the tagger works through the audio. ``prepared`` is what
    :func:`prepare` found, so the audio isn't probed or tagged twice.
    """
    voices_from = _voices_from(mix_path, stem_path)
    if _left_alone(segments, voices_from, prepared):
        return segments
    try:
        return _apply(segments, (mix_path, voices_from or None), pause, getattr(prepared, "steps", None))
    except _ANY_EXCEPTION as exc:
        logger.warning("[Sung] Sung lines left as decoded: %s: %s", type(exc).__name__, exc)
        return segments


def _left_alone(segments: list, voices_from: Optional[str], prepared: Optional[Prepared]) -> bool:
    """Nothing to judge, a request this setting doesn't act on, or audio ``prepare`` found too short."""
    return not segments or voices_from is None or bool(getattr(prepared, "short", False))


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


def _apply(segments: list, paths: tuple, pause: Optional[Callable[[], Any]], steps: Any = None) -> list:
    mix_path, stem_path = paths
    started = time.monotonic()
    steps = _given_or_tagged(steps, mix_path, bool(stem_path), pause)
    if steps is None:
        return segments
    tags = sound_tagger.segment_tags(steps, segments, config_sung.SUNG_LINES_TAGGER_STEP_SEC)
    limits = _limits()
    # Nothing sung, or nothing to drop: the stem is not decoded and the voice model is not loaded.
    voices = _voices(stem_path, segments, pause) if _judges_voices(tags, limits) else None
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


def _given_or_tagged(steps: Any, mix_path: str, checked: bool, pause: Optional[Callable[[], Any]]) -> Any:
    """The steps :func:`prepare` already made, else the tagger's over the request's audio now."""
    return _steps(mix_path, checked, pause) if steps is None else steps


def _steps(mix_path: str, checked: bool, pause: Optional[Callable[[], Any]]) -> Any:
    """The tagger's Speech and Singing per step over the request's audio; None when ``auto`` (``checked``) leaves it alone."""
    cached = selective_isolation.cached_steps(mix_path, config_sung.SUNG_LINES_TAGGER_STEP_SEC)
    if cached is not None:
        return _long_enough(cached, checked, selective_isolation.cached_seconds(mix_path))
    early = early_tagging.take(mix_path)
    return _tagged(mix_path, checked, pause) if early is None else early.result(pause)


def _tagged(mix_path: str, checked: bool, pause: Optional[Callable[[], Any]]) -> Any:
    """The tagger over the request's audio now; None when ``auto`` (``checked``) leaves it alone."""
    mix = _audio_to_judge(mix_path, checked)
    if mix is None:
        return None
    return sound_tagger.tags(mix, sung_models.tagger_weights(), pause, config_sung.SUNG_LINES_TAGGER_STEP_SEC)


def _long_enough(steps: Any, checked: bool, seconds: float) -> Any:
    """Tags selective isolation already computed, or None when ``auto`` (``checked``) leaves audio this short alone.

    ``seconds`` is the audio's real length: the tag count rounds it up to a whole step.
    """
    return None if checked and _too_short(seconds) else steps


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


def _judges_voices(tags: Any, limits: sung_rule.Thresholds) -> bool:
    """Whether to read voices: only to drop background songs (SUNG_LINES_DROP_BACKGROUND), and only when something is sung."""
    return config_sung.SUNG_LINES_DROP_BACKGROUND and _any_sung(tags, limits)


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
        mark_short_run_sec=config_sung.SUNG_LINES_MARK_SHORT_RUN_SEC,
        mark_short_ratio=config_sung.SUNG_LINES_MARK_SHORT_RATIO,
    )


def _flagged(segment: Any, verdict: Optional[str]) -> Any:
    """The segment, with ``sung`` when it is sung and ``scene`` when its voice matched a speaker."""
    if verdict is None:
        return segment
    flags = {"sung": True, "scene": True} if verdict == sung_rule.SCENE else {"sung": True}
    return {**segment, **flags}
