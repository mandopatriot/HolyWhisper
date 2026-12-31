"""CTranslate2 faster-whisper engine wrapper."""

import importlib
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

from modules.core import config, config_fw_vad, config_sung, download_lock, engine_registry, model_integrity, model_provisioning
from modules.inference.engines import (
    extra_speech,
    fw_added_lines,
    fw_early_stop,
    fw_features,
    fw_flat_redecode,
    fw_last_frame,
    fw_no_word_times,
    fw_word_lead,
)
from modules.inference.engines.base import BaseASREngine

logger = logging.getLogger(__name__)


def vad_parameters() -> dict:
    """faster-whisper's VAD options: threshold and minimum silence, plus speech padding when
    ``VAD_SPEECH_PAD_MS`` is set (unset leaves faster-whisper's own 400 ms)."""
    return config_fw_vad.with_speech_pad({"min_silence_duration_ms": config.VAD_MIN_SILENCE_DURATION_MS, "threshold": config.VAD_THRESHOLD})


@dataclass(frozen=True)
class LoadOptions:
    """Where and how CTranslate2 should load the model.

    One value rather than five parameters threaded through __init__, the purge decision,
    the cached-snapshot retry and the reload. Every one of those passed the same five
    unchanged, so each was another place for them to be reordered or dropped silently --
    they are positional-compatible types (two str, an int, a str, an Optional[str]).
    Frozen: a retry must load with exactly what the first attempt used, or the recovery
    proves nothing about the failure it is recovering from.
    """

    device: str
    device_index: int = 0
    compute_type: str = "int8"
    cpu_threads: int = 4
    download_root: Optional[str] = None


def _looks_like_filesystem_path(model_id: str) -> bool:
    """True for local weights. A Hugging Face repo id ("Systran/faster-whisper-large-v3") also has a "/".

    Anything that exists, and the configured cache dir even when relative and missing, is a path.
    """
    if os.path.isabs(model_id) or os.path.exists(model_id) or model_id.startswith((".", "~")):
        return True
    return os.path.abspath(model_id) == os.path.abspath(config.CT2_CACHE_DIR)


def _existing_ct2_dir(model_id: str) -> str:
    """An existing weights directory, refused when it holds OpenVINO IR (CTranslate2 cannot read it, and the purge would delete it)."""
    if model_integrity.verify_openvino_model_dir(model_id):
        raise RuntimeError(f"Faster-Whisper cannot load OpenVINO weights at {model_id}")
    return model_id


def _provision_ct2_dir(model_id: str) -> str:
    """Download the default weights into a missing CT2_CACHE_DIR. Any other missing directory is the operator's: say so."""
    if os.path.abspath(model_id) != os.path.abspath(config.CT2_CACHE_DIR):
        raise RuntimeError(f"CTranslate2 weights are missing at {model_id}")
    logger.warning("[FasterWhisper] CT2 weights missing at %s; provisioning before load.", model_id)
    model_provisioning.ensure_ct2_whisper(model_id, config.CT2_REPO_ID)
    if not model_integrity.verify_ct2_model_dir(model_id):
        raise RuntimeError(f"CTranslate2 weights are missing at {model_id}")
    return model_id


def _ensure_ct2_weights(model_id: str) -> str:
    """The model to hand WhisperModel: a repo id as is, a local directory only once it exists.

    A missing directory was passed straight through, and WhisperModel took it for a Hugging Face repo
    id and failed with HFValidationError, which the purge and cached-snapshot retry cannot recover.
    That happens when startup provisioning gave up, or after the purge deleted the directory, and
    every later load then failed until a restart. An existing but corrupt CT2 directory is left to
    the load and purge path, which already recovers it.
    """
    if not _looks_like_filesystem_path(model_id):
        return model_id
    if os.path.isdir(model_id):
        return _existing_ct2_dir(model_id)
    if os.path.exists(model_id):
        raise RuntimeError(f"CTranslate2 weights must be a directory, not a file: {model_id}")
    return _provision_ct2_dir(model_id)


def _init_whisper_model(model_id: str, options: LoadOptions):
    faster_whisper = importlib.import_module("faster_whisper")
    fw_last_frame.skip(faster_whisper.WhisperModel)
    fw_no_word_times.bear(faster_whisper.WhisperModel)
    fw_early_stop.listen_on(faster_whisper.WhisperModel)
    fw_features.in_pieces(faster_whisper.WhisperModel)
    return faster_whisper.WhisperModel(
        _ensure_ct2_weights(model_id),
        device=options.device,
        device_index=options.device_index,
        compute_type=options.compute_type,
        cpu_threads=options.cpu_threads,
        download_root=options.download_root,
    )


class FasterWhisperEngine(BaseASREngine):
    """CTranslate2 faster-whisper engine."""

    #: Which engine this is, for a caller holding only the model (resume_tail).
    engine_type = engine_registry.ENGINE_FASTER_WHISPER

    def __init__(
        self,
        model_id: str,
        *,
        device: str,
        device_index: int = 0,
        compute_type: str = "int8",
        cpu_threads: int = 4,
        download_root: Optional[str] = None,
    ):
        options = LoadOptions(
            device=device,
            device_index=device_index,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            download_root=download_root,
        )
        try:
            self.model = _init_whisper_model(model_id, options)
        except (RuntimeError, ValueError, OSError, EOFError) as first_err:
            if not self._maybe_retry_after_purge(model_id, first_err, options):
                raise
        #: Where the model actually landed. Without it the isolated proxy had no device to
        #: report, so with isolation on -- the default -- the dashboard's ASR chip fell back
        #: to predicting from configuration on the most common engine in the project.
        self.device = self._loaded_device(options.device)
        self.model_id = model_id
        self.word_lead = fw_word_lead.lead_for(model_id)
        fw_early_stop.switch(self.model, self.device, model_id)
        if config_sung.SUNG_LINES_RECOVER > 0 or config_sung.SUNG_LINES_RECOVER_SPEECH > 0:
            extra_speech.faster_whisper_reachable()  # warns at load when a faster-whisper update moved the VAD hook

    def _loaded_device(self, requested: str) -> str:
        """The device CTranslate2 placed the model on, not the one it was asked for.

        "auto" is resolved inside CTranslate2, and a CUDA request served by a build without
        GPU support quietly becomes the CPU -- exactly the substitution the ASR chip exists
        to surface. Falls back to the request only when the handle cannot be read.
        """
        handle = getattr(getattr(self, "model", None), "model", None)
        return str(getattr(handle, "device", "") or requested)

    def _maybe_retry_after_purge(self, model_id: str, first_err: Exception, options: LoadOptions) -> bool:
        if os.path.isdir(model_id):
            return self._purge_or_wait(model_id, first_err) and self._reload_whisper_model_safe(model_id, options)

        return self._try_retry_cached_model(model_id, first_err, options)

    def _purge_or_wait(self, model_id: str, first_err: Exception) -> bool:
        """Delete a damaged model. True when it was only unfinished, and another container's download has completed it meanwhile."""
        if model_integrity.verify_ct2_model_dir(model_id):
            return False
        with download_lock.held(model_id):
            whole = model_integrity.verify_ct2_model_dir(model_id)
            if not whole:
                self._purge_corrupted_local_dir(model_id, first_err)
            return whole

    @staticmethod
    def _is_foreign_model_dir(path: str) -> bool:
        """True when the directory holds another engine's weights.

        A failed CTranslate2 load is not evidence that the directory is corrupt: it may
        simply belong to a different runtime. Purging an OpenVINO IR here would delete a
        valid model the Intel engine still needs.
        """
        if model_integrity.verify_openvino_model_dir(path):
            logger.warning(
                "[FasterWhisper] Refusing to purge %s: it is a valid OpenVINO model directory, not a corrupt CTranslate2 one.",
                path,
            )
            return True
        return False

    def _purge_corrupted_local_dir(self, model_id: str, first_err: Exception) -> bool:
        """Delete a damaged CTranslate2 directory of the server's own. False when it stays."""
        if self._is_foreign_model_dir(model_id) or model_integrity.verify_ct2_model_dir(model_id):
            return False
        logger.warning(
            "[FasterWhisper] Corrupted local model dir detected (%s, error: %s).",
            model_id,
            first_err,
        )
        return model_integrity.purge_corrupted_path(model_id, description=f"Faster-Whisper model path ({model_id})")

    def _find_latest_snapshot(self, snapshots_dir: str) -> Optional[str]:
        if not os.path.isdir(snapshots_dir):
            return None
        snapshots = [f.path for f in os.scandir(snapshots_dir) if f.is_dir()]
        return max(snapshots, key=os.path.getmtime, default=None)

    def _resolve_hf_snapshot_dir(self, model_id: str, download_root: Optional[str]) -> Optional[str]:
        if not download_root:
            return None
        direct_path = os.path.join(download_root, model_id)
        if os.path.isdir(direct_path):
            return direct_path
        hf_repo_name = f"models--{model_id.replace('/', '--')}"
        snapshots_dir = os.path.join(download_root, hf_repo_name, "snapshots")
        return self._find_latest_snapshot(snapshots_dir) or direct_path

    def _try_retry_cached_model(self, model_id: str, first_err: Exception, options: LoadOptions) -> bool:
        target_dir = self._resolve_hf_snapshot_dir(model_id, options.download_root)
        if not (target_dir and os.path.isdir(target_dir)):
            return False
        return self._purge_corrupted_local_dir(target_dir, first_err) and self._reload_whisper_model_safe(model_id, options)

    def _reload_whisper_model_safe(self, model_id: str, options: LoadOptions) -> bool:
        try:
            self.model = _init_whisper_model(model_id, options)
            logger.info("[FasterWhisper] Model successfully recovered and reloaded on retry.")

            return True
        except (RuntimeError, ValueError, OSError, EOFError) as retry_err:
            logger.exception("[FasterWhisper] Retry after purge failed: %s", retry_err)
            return False

    def transcribe(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        **kwargs: Any,
    ):
        params = {
            "beam_size": config.DEFAULT_BEAM_SIZE,
            "initial_prompt": initial_prompt,
            "vad_filter": vad_filter,
            "vad_parameters": vad_parameters(),
            "word_timestamps": word_timestamps,
            # Defends against the recorded long-form decoder-loop defect ("el veloz zorro
            # marron salta sobre el perro perezoso" x18; verified 2026-09-01 on RTX 3080).
            # faster-whisper defaults to condition_on_previous_text=True, which is exactly
            # the mechanism that sustains a loop: once a chunk degenerates, its own
            # repeated output becomes the prompt for the next chunk, so the model keeps
            # regenerating it. False breaks that feedback path.
            # no_repeat_ngram_size is CTranslate2-native n-gram blocking: it stops the
            # exact same run of tokens (a full sentence, here) from being reproduced
            # verbatim inside one chunk, which condition_on_previous_text=False alone does
            # not prevent. Both are overridable via kwargs for a caller that wants the
            # library defaults back.
            "condition_on_previous_text": False,
            "no_repeat_ngram_size": 3,
            # Re-detect the language on every 30-second window instead of committing to
            # one for the whole file. Whisper decodes a single language per window, so on
            # audio that changes language the decoder emits the dominant language's words
            # over everything else -- the recorded `windows` and `quiet` defects.
            #
            # It is free: faster-whisper runs the detection on the encoder output it has
            # already computed for that window, not a second pass. Measured on 24
            # single-language clips, mean word overlap was 0.8684 either way and no clip
            # changed its reported language, so there is nothing to trade off on ordinary
            # audio.
            #
            # `language is None` matters. multilingual=True overrides an explicitly
            # requested language: forcing "fr" on Spanish audio returns Spanish text while
            # still reporting language="fr". Better transcription, but it silently ignores
            # what the caller asked for and then misreports it, so an explicit request
            # keeps the old single-language behaviour.
            "multilingual": language is None,
        }
        extra, only_silence = extra_speech.take(kwargs), kwargs.pop(fw_flat_redecode.ONLY_SILENCE_BETWEEN, False)
        params.update(kwargs)
        # SUNG_LINES_RECOVER's sung seconds join faster-whisper's own VAD regions. Only where that
        # VAD runs: a call decoding clips (vad_filter off) already says exactly what to decode.
        uses_vad = bool(params["vad_filter"]) and "clip_timestamps" not in params
        with extra_speech.faster_whisper_vad(extra if uses_vad else []):
            result = self.model.transcribe(audio_path, language=language, task=task, **params)
        asked, device = {**params, "language": language, "task": task}, getattr(self, "device", "")
        asked[fw_flat_redecode.ONLY_SILENCE_BETWEEN] = only_silence

        def repair(lines: tuple) -> tuple:
            return fw_flat_redecode.wrap(self.model, audio_path, lines, asked, device)

        result = fw_added_lines.around(repair, result) if fw_early_stop.searches(self.model) else repair(result)
        return fw_word_lead.corrected(result, self.word_lead) if params["word_timestamps"] else result

    def detect_language(self, audio: Any):
        """Identify the language of audio, given either a path or decoded samples.

        Callers hand this a *path*, because the isolated proxy can only accept one -- samples
        would have to be copied across a pipe (see IsolatedEngine.detect_language). This
        engine is the in-process half of the same interface, and faster-whisper's own
        detect_language does not decode: it goes straight to the feature extractor, which
        reads ``waveform.dtype``. So a path reached it as a str and raised
        "'str' object has no attribute 'dtype'" -- an HTTP 500 from every gap-fill, but only
        with ASR_ISOLATE_ENGINES=0, which is why the isolated default never showed it.

        An English-only model, such as small.en, can't be asked: CTranslate2 raises an error each time.
        """
        if not self.model.model.is_multilingual:
            return "en", 1.0, [("en", 1.0)]
        if isinstance(audio, str):
            # Resolved here rather than at module scope: vad reaches for faster-whisper's
            # audio helpers and raises when they are absent, which would make an optional
            # dependency fatal to importing this module at all. import_module keeps that
            # deferral without an inline suppression, which this repo does not allow.
            vad = importlib.import_module("modules.inference.pipeline.vad")
            audio = vad.decode_audio(audio)
        return self.model.detect_language(audio)

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
