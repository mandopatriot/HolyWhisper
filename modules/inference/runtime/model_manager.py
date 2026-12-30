"""
High-Level Model Orchestration and Hardware Lifecycle Management for HolyWhisper.
"""

import importlib
import logging
import os
import sys
import threading
import time
import typing

from modules.core import config, logging_setup, model_provisioning, utils
from modules.inference import scheduler, stopping
from modules.inference.engines import engine_factory
from modules.inference.pipeline import language_detection, post_processing, preprocessing, speech_check, speech_starts, sung_lines, vad
from modules.inference.pipeline.language_detection_core import (
    run_batch_language_detection,
    run_batch_language_detection_direct,
    run_language_detection,
    run_language_detection_core,
)
from modules.inference.pipeline.preprocessing import isolated, stems
from modules.inference.pipeline.selective_isolation import isolate as isolate_vocals
from modules.inference.runtime import (
    decode_options,
    gap_filling,
    init_failures,
    language_runs,
    preprocessor_pool,
    resumable_decode,
    run_decoding,
    segment_languages,
    speech_clips,
    translation_swap,
    word_timing,
)
from modules.inference.runtime.concurrency import _check_preemption, _get_current_task_info, model_lock_ctx
from modules.inference.runtime.model_lifecycle import (
    _clear_uvr_models,
    _clear_whisper_models,
    _format_reclamation_delta,
    _format_reclamation_memory,
    _read_reclamation_memory_snapshot,
    _run_garbage_collection_and_reclamation,
    _take_models_if_idle,
)

__all__ = ["run_language_detection_core", "run_language_detection", "run_batch_language_detection", "run_batch_language_detection_direct"]


def early_task_registration(task_type="ASR/LD", stage="Initializing", filename=None, is_priority=False):
    """Register a task through the scheduler compatibility surface."""
    return scheduler.early_task_registration(task_type=task_type, stage=stage, filename=filename, is_priority=is_priority)


def update_task_metadata(**kwargs):
    """Forward task metadata updates to the scheduler."""
    return scheduler.update_task_metadata(**kwargs)


def record_task_failure(msg: str, code: int = 400, context: str = "Task") -> None:
    """Forward failure recording to the scheduler."""
    return scheduler.record_task_failure(msg, code, context)


def update_task_progress(progress, stage=None):
    """Forward task progress updates to the scheduler."""
    return scheduler.update_task_progress(progress, stage=stage)


def is_engine_initialized():
    """Return whether the engine is initialized."""
    return scheduler.is_engine_initialized()


def is_uvr_actually_loaded():
    """Return whether UVR is loaded under the public runtime API name."""
    return any(getattr(preprocessor, "separator", None) is not None for preprocessor in PREPROCESSOR_POOL.values())


def _post_process_results(result, audio_path=None):
    """Apply the transcription post-processing filters used by the runtime pipeline."""
    return post_processing.post_process_results(result, audio_path)


def get_status():
    """Return dashboard status payload for runtime callers."""
    return {"active_units": list(MODEL_POOL.keys()), "total_units": len(config.HARDWARE_UNITS)}


def dummy_engine(*args, **kwargs):
    """Placeholder callable so the lazy engine slots below start out type-correct."""
    return (args, kwargs)


def is_engine_actually_loaded() -> bool:
    """Return whether any primary model remains loaded."""
    return bool(MODEL_POOL)


# Lazy load containers for engines
_ENGINES: typing.Dict[str, typing.Any] = {"WhisperModel": dummy_engine, "ctranslate2": dummy_engine, "IntelWhisperEngine": dummy_engine}


def _lazy_import_engines():
    """Lazily import inference engines to save 500MB+ RAM during startup."""
    if _ENGINES["WhisperModel"] is dummy_engine:
        try:
            faster_whisper = importlib.import_module("faster_whisper")
            ctranslate2 = importlib.import_module("ctranslate2")
            _ENGINES["WhisperModel"] = faster_whisper.WhisperModel
            _ENGINES["ctranslate2"] = ctranslate2
            # Ensure VAD monkeypatching is applied after faster_whisper load
            vad.lazy_import_vad()
            if config.ASR_ENGINE == "INTEL-WHISPER":
                intel_engine = importlib.import_module("modules.inference.engines.intel_engine")
                _ENGINES["IntelWhisperEngine"] = intel_engine.IntelWhisperEngine
        except ImportError as e:
            logger.warning("[Engine] Failed to lazy load engines: %s", e)


# Ensure external AI engines log to our task-aware system
logging.getLogger("faster_whisper").setLevel(logging.INFO)
logging.getLogger("audio_separator").setLevel(logging.INFO)

TASK_LOGS = logging_setup.TASK_LOGS
logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

#: Re-exported from init_failures: the same dict object, so a write through either name is
#: visible to both. concurrency.py and the tests read it as model_manager.LAST_INIT_ERROR.
LAST_INIT_ERROR = init_failures.LAST_INIT_ERROR

MODEL_POOL = {}
PREPROCESSOR_POOL = {}

_LIFECYCLE_STATE = {"last_activity": time.time(), "monitor_started": False}
_MONITOR_LOCK = threading.Lock()


CLEANER_STATE = {"timer": None}
_CLEANER_TIMER_LOCK = threading.Lock()
_POOL_LOCK = threading.Lock()


def _resolve_preprocessor_for_unit(unit_id: str):
    """Pick the preprocessor for ``unit_id``; the policy lives in preprocessor_pool."""
    return preprocessor_pool.resolve_preprocessor_for_unit(PREPROCESSOR_POOL, unit_id)


def _preferred_preprocessor() -> typing.Any:
    """Return a preprocessor pinned to the configured preprocess device when available."""
    return preprocessor_pool.preferred_preprocessor(PREPROCESSOR_POOL)


def load_model():
    """Initializes hardware resource mapping without eager RAM loading."""
    for unit in config.HARDWARE_UNITS:
        # Initialize preprocessor managers (they are lazy and won't load models yet)
        PREPROCESSOR_POOL[unit["id"]] = preprocessing.create_manager(unit)

    scheduler.STATE.engine_initialized = True
    if config.ENABLE_VOCAL_SEPARATION:
        scheduler.STATE.uvr_loaded = True
    return True


# Alias for backward compatibility with tests
init_pool = load_model


def _build_engine(engine_type: str, model_id: str, unit: dict):
    """Create the engine for ``unit``, in-process or behind a worker."""
    if not getattr(config, "ISOLATE_ENGINES", False):
        return engine_factory.create_engine(engine_type, model_id, unit)
    # Imported lazily so a deployment with isolation disabled never pays for the
    # multiprocessing machinery.
    isolated_engine = importlib.import_module("modules.inference.engines.isolated_engine")
    return isolated_engine.IsolatedEngine(engine_type, model_id, unit)


def init_unit(unit):
    """Loads model for a specific hardware unit."""
    _lazy_import_engines()
    with _POOL_LOCK:
        # Bound before the try: the handler reports it, and the first statements inside can
        # themselves fail, which would turn the real error into a NameError naming nothing.
        engine_type = getattr(config, "ASR_ENGINE", "")
        try:
            engine_type = config.engine_for_unit(unit)
            model_id = config.model_id_for_engine(engine_type)
            logger.info("[Engine] Loading %s (%s) on %s...", model_id, engine_type, unit["name"])

            model = _build_engine(engine_type, model_id, unit)

            MODEL_POOL[unit["id"]] = model
            PREPROCESSOR_POOL[unit["id"]] = preprocessing.create_manager(unit)
            scheduler.STATE.whisper_loaded = True
            scheduler.STATE.engine_initialized = True
            LAST_INIT_ERROR.pop(unit["id"], None)
            logger.info("[Engine] %s ready.", unit["id"])
        except (ValueError, RuntimeError, ImportError, AttributeError, KeyError, OSError, TypeError) as e:
            init_failures.record_init_failure(engine_type, unit, e)


def bring_back(unit):
    """Load the unit's engine again when its worker ended since. If it can't, the pool drops it, as after a failed first load."""
    engine = MODEL_POOL[unit["id"]]
    if getattr(type(engine), "IS_ISOLATED_ENGINE", False) is not True:
        return
    try:
        engine.load_again_if_ended()
    except (RuntimeError, OSError) as e:  # OSError: the machine has no memory or no process left for the worker
        MODEL_POOL.pop(unit["id"], None)
        init_failures.record_init_failure(engine.engine_type, unit, e)


@sung_lines.early_tags()
def run_transcription(
    audio_path,
    language,
    task,
    *,
    initial_prompt=None,
    vad_filter=True,
    word_timestamps=False,
    **kwargs,
):
    """Executes ASR inference with hardware locking.

    ``auto_detected`` rides in kwargs rather than widening a signature that is at its
    argument limit.
    """
    forced = decode_options.force_transcription(kwargs.get("force_transcription"))
    # The engines match the task exactly -- faster-whisper looks up the `<|task|>` token and
    # the Intel engine falls back to transcribe on anything outside its mapping -- so a
    # client's "Translate" is folded here, once, before any of them sees it.
    task = str(task or "transcribe").strip().lower()
    _LIFECYCLE_STATE["last_activity"] = time.time()
    perf = {"dur_iso": 0}
    with model_lock_ctx() as (model, unit_id), translation_swap.for_unit(model, unit_id, task, _build_engine) as model:
        _update_audio_duration_metadata(audio_path)

        processed_path = _isolate_vocals_if_needed(audio_path, unit_id, perf, model)
        # Whether the *caller* named a language, which is not the same as whether one has
        # arrived here. The route resolves an auto-detected language up front unless vocal
        # separation is going to run, so on the default configuration `language` is already
        # concrete by this point and `not language` reported False for every request -- which
        # silently disabled per-window re-detection and gap filling on exactly the path most
        # deployments use. `auto_detected` carries the caller's intent past that detection;
        # `not language` remains the fallback for callers that do not pass it.
        was_auto_detect = (not language) if kwargs.get("auto_detected") is None else kwargs["auto_detected"]
        # The montage's "multilingual suspected" flag is discarded on purpose: computed from a
        # handful of windows, it reads a code-switching film as monolingual (config_segmentation).
        try:
            check_preemption()  # inside the try: the job may stop here, and the stem must go
            language, _suspected = _detect_language_after_isolation(language, processed_path, model)
            # A translation is English whatever was spoken, so a named language there is the main
            # audio, not the output: every language in the file is translated from itself. Only a
            # transcription in a named language is decoded as one -- that is what was asked to read
            # -- unless transcription is forced, which translates the other languages instead.
            follows_switches = was_auto_detect or decode_options.translates(task) or forced

            params = {
                "language": language,
                "task": task,
                "mix_path": audio_path,  # the audio before isolation, for sung_lines
                "initial_prompt": initial_prompt,
                "vad_filter": vad_filter,
                "word_timestamps": word_timestamps,
                # Whether the caller forced a language, and whether the decode may still follow
                # a switch: a forced transcription is never second-guessed by a gap in another.
                "was_auto_detect": was_auto_detect,
                "follows_switches": follows_switches,
                "force_transcription": forced,
            }
            return _execute_transcription_pipeline(
                model,
                processed_path,
                params=params,
                unit_id=unit_id,
                perf=perf,
            )
        finally:
            _cleanup_isolated_file_safe(audio_path, processed_path)


def _update_audio_duration_metadata(audio_path):
    try:
        audio_duration = utils.get_audio_duration(audio_path)
        scheduler.update_task_metadata(video_duration=audio_duration)
    except _ANY_EXCEPTION as e:
        logger.warning("[Engine] Failed to get audio duration early: %s", e)


def will_isolate_vocals() -> bool:
    """Whether this request will run vocal separation inside the transcription pipeline.

    Callers use this to decide whether to detect the language up front or leave it to
    run_transcription, which detects *after* separation so detection sees the same clean
    audio the decoder does (and so the dashboard never shows separation after detection).
    """
    clean_audio_override = getattr(utils.THREAD_CONTEXT, "clean_audio", None)
    return config.ENABLE_VOCAL_SEPARATION if clean_audio_override is None else bool(clean_audio_override)


def _detect_language_after_isolation(language, processed_path, model):
    """Detect the language on already-separated audio, reusing the held unit.

    Returns (language, multilingual_suspected). An explicit request short-circuits with
    suspected=False: forcing one language throughout is exactly what the caller asked
    for, and per-segment re-detection must never override that.
    """
    if language:
        return language, False
    res = language_detection.run_voting_detection_on_isolated(processed_path, model, sys.modules[__name__])
    detected = (res or {}).get("detected_language")
    if not detected:
        logger.info("[LD] No confident consensus on separated audio; leaving detection to the engine.")
    return detected, bool((res or {}).get("multilingual_suspected"))


def _isolate_vocals_if_needed(audio_path, unit_id, perf, model=None):
    processed_path = audio_path
    if will_isolate_vocals():
        perf["start_iso"] = time.time()
        check_preemption()
        sung_lines.tag_early(audio_path, model, _resolve_preprocessor_for_unit(unit_id), resumable_decode.preemption_pending)
        # force: the request asked for it (clean_audio=true). Without it the preprocessor checks
        # ENABLE_VOCAL_SEPARATION again (off by default) and returned the original audio.
        stems.forget_client_note()
        with isolated.film_isolates():
            processed_path = isolate_vocals(audio_path, unit_id, run_vocal_isolation_direct, check_preemption)
        isolated.make_room_for(model)  # the film is read and scanned before its decode begins
        perf["dur_iso"] = time.time() - perf["start_iso"]
        perf["client_note"] = stems.client_note()
        if perf["client_note"]:
            scheduler.update_task_metadata(**perf["client_note"])
    return processed_path


def _execute_transcription_pipeline(model, processed_path, *, params, unit_id, perf) -> dict:
    language = params.get("language")
    task = params.get("task")
    was_auto_detect = params.get("was_auto_detect", not language)
    follows_switches = params.get("follows_switches", was_auto_detect)
    op_name = "translation" if decode_options.translates(task) else "transcription"
    logger.info("[ASR] Starting %s on hardware unit %s", op_name, unit_id)

    perf["start_inf"] = time.time()
    check_preemption()
    scheduler.update_task_metadata(start_inference=perf["start_inf"])
    scheduler.update_task_progress(None, "Inference")
    check_preemption()
    # Regions -> per-region language -> runs of one language -> one decoder call per language, each told its language
    # (run_decoding). Detection runs before the decode because the runs are what make decoding by region safe on film that
    # is not code-switching at all: a decode window of one line is mislabelled one time in five, a run of several seconds is not.
    # For the subtitle layout, from here on: the scan before the decode counts too.
    speech_starts.begin(getattr(model, "engine_type", ""))
    regions = speech_clips.regions_for(processed_path, follows_switches)
    runs = language_runs.build(regions, segment_languages.for_clips(model, processed_path, regions, check_preemption), language)
    sung = sung_lines.prepare(params.get("mix_path"), processed_path, check_preemption, model)  # SUNG_LINES_RECOVER
    call_options = decode_options.for_decode(params, was_auto_detect) | sung.decode_options(model)
    results, info, clip_regions = run_decoding.decode(
        model,
        processed_path,
        runs,
        options=call_options,
        consume={
            "task": task,
            "preemption_check": check_preemption,
            # Non-blocking; a decode that pauses closes its stream first (resumable_decode).
            "pause_pending": resumable_decode.preemption_pending,
        },
    )

    # Per run where runs exist, one coarse file-level entry otherwise. The runs are what each
    # decoder call was told to decode in, so their languages are the segments' languages by
    # construction. Not behind a whole-file "is this multilingual" gate: every such signal
    # measured reads a genuinely code-switching film as monolingual, because the montage
    # samples a few windows across two hours and the foreign passages fall between them.
    language_spans = segment_languages.spans_for(runs, results, info)
    if follows_switches and config.ASR_MULTILINGUAL_SEGMENTATION:
        results, language_spans = gap_filling.fill_language_gaps(
            model,
            processed_path,
            results,
            language_spans,
            decoded_spans=clip_regions,
            runs=runs,
            options=decode_options.for_gaps(call_options),
            duration_sec=info.duration,
            unit_id=unit_id,
            preemption_check=check_preemption,
        )

    # Inside the timed span: the speech check's VAD pass is part of producing the transcript.
    results = speech_check.drop_unspoken_stock_phrases(results, processed_path)
    results = sung_lines.apply(results, params.get("mix_path"), processed_path, check_preemption, sung)
    utils.THREAD_CONTEXT.client_gone = None  # the transcript is made: finish it, for the history, even if the client leaves now
    perf["dur_inf"] = time.time() - perf["start_inf"]
    perf["dur_queue"] = _get_queue_duration_from_registry()

    res = {
        "text": "",  # Placeholder
        "segments": results,
        "language": info.language,
        "language_probability": info.language_probability,
        "video_duration_sec": info.duration,
        "segment_languages": language_spans,
        "performance": {
            "queue_sec": round(perf["dur_queue"], 2),
            "isolation_sec": round(perf["dur_iso"], 2),
            "inference_sec": round(perf["dur_inf"], 2),
        },
    } | perf.get("client_note", {})

    res = post_processing.post_process_results(res)
    res.update(word_timing.markers(getattr(model, "engine_type", ""), res["segments"], getattr(model, "model_id", None)))
    res["text"] = utils.generate_srt(res)
    check_preemption()
    scheduler.update_task_metadata(result=res, status="completed", progress=100)
    model_provisioning.TRANSCRIBED.set()
    return res


def _cleanup_isolated_file_safe(audio_path, processed_path):
    if processed_path != audio_path and os.path.exists(processed_path):
        try:
            os.remove(processed_path)
        except (IOError, OSError):
            logger.debug("[Engine] Failed to clean up isolated file")


def _get_queue_duration_from_registry():
    """Read queue duration from a single task-registry snapshot."""
    task_id, _, _, _, _, _ = _get_current_task_info()
    snapshot_now = time.time()
    with scheduler.STATE.task_registry_lock:
        task_entry = scheduler.STATE.task_registry.get(task_id) if task_id else None
        start_active = task_entry.get("start_active", snapshot_now) if task_entry else snapshot_now
        start_time = task_entry.get("start_time", snapshot_now) if task_entry else snapshot_now
    return start_active - start_time


def run_vocal_isolation(audio_path, force=False):
    """Performs UVR vocal isolation using the appropriate hardware unit."""
    with model_lock_ctx() as (_, unit_id):
        return run_vocal_isolation_direct(audio_path, unit_id, force)


def run_vocal_isolation_direct(audio_path, unit_id, force=False, stage="Vocal Separation"):
    """Direct isolation without re-acquiring the lock."""
    preprocessor = _resolve_preprocessor_for_unit(unit_id)
    if not preprocessor:
        stems.note_isolation_skipped(audio_path, stems.NO_SEPARATOR)
        return resumable_decode.record_skip(audio_path, stage)

    result_path = resumable_decode.separate(preprocessor, audio_path, force=force, stage=stage, preemption_check=check_preemption)
    if preprocessor.separator:
        scheduler.STATE.uvr_loaded = True

    # Immediate offload to save 2-4GB during the long transcription phase
    if config.AGGRESSIVE_OFFLOAD:
        preprocessor.offload()

    return result_path


def _run_idle_cleanup(timer_handle=None):
    """Timer callback to unload models when idle."""
    logger.info("[Engine] Idle timeout reached. Purging models from memory...")
    unload_models()
    with _CLEANER_TIMER_LOCK:
        if timer_handle is None or CLEANER_STATE["timer"] is timer_handle:
            CLEANER_STATE["timer"] = None


def _schedule_idle_cleanup():
    """Schedules model unloading after idle timeout."""
    if config.MODEL_IDLE_TIMEOUT <= 0:
        return
    with _CLEANER_TIMER_LOCK:
        if CLEANER_STATE["timer"] is not None:
            CLEANER_STATE["timer"].cancel()
        timer_handle = None

        def _cleanup_callback():
            _run_idle_cleanup(timer_handle)

        timer_handle = threading.Timer(config.MODEL_IDLE_TIMEOUT, _cleanup_callback)
        CLEANER_STATE["timer"] = timer_handle
        timer_handle.daemon = True
        timer_handle.start()
        logger.info("[Engine] Scheduled memory cleanup in %ds", config.MODEL_IDLE_TIMEOUT)


def _cancel_idle_cleanup():
    """Cancels any scheduled model unloading."""
    with _CLEANER_TIMER_LOCK:
        if CLEANER_STATE["timer"] is not None:
            CLEANER_STATE["timer"].cancel()
            CLEANER_STATE["timer"] = None
            logger.info("[Engine] Cancelled scheduled memory cleanup because a new task arrived")


def _shutdown_isolated_workers() -> None:
    """Terminate every engine worker, which is the only way device memory comes back.

    In-process teardown reclaims none of a CUDA/OpenVINO context's device memory --
    an idle purge on this codebase logged ``CUDA VRAM=193 MB -> 193 MB (Delta: +0 MB)``.
    Killing the process returns it to the OS unconditionally; the next request respawns
    a worker and reloads on demand.
    """
    try:
        isolated_engine = importlib.import_module("modules.inference.engines.isolated_engine")
        isolated_engine.shutdown_all()
    except (ImportError, RuntimeError, OSError) as exc:
        logger.warning("[Engine] Failed to shut down isolated engine workers: %s", exc)

    try:
        isolated_prep = importlib.import_module("modules.inference.pipeline.preprocessing.isolated")
        isolated_prep.shutdown_all()
    except (ImportError, RuntimeError, OSError) as exc:
        logger.warning("[Engine] Failed to shut down isolated preprocessing workers: %s", exc)


def unload_models():
    """Purge all models from RAM/VRAM with extreme prejudice, unless a request is active."""
    if stopping.REQUESTED.is_set():
        return  # the memory goes with the process, and a worker asked to unload now raises JobAbandoned
    with _POOL_LOCK:
        if (models := _take_models_if_idle(MODEL_POOL)) is None:
            return
        mem_before = _read_reclamation_memory_snapshot()
        logger.info("[Engine] Aggressive Offload: Purging models. Current memory: %s", _format_reclamation_memory(mem_before))
        whisper_count = _clear_whisper_models(models)
        uvr_count = _clear_uvr_models(PREPROCESSOR_POOL)
        _run_garbage_collection_and_reclamation(_ENGINES)
        _shutdown_isolated_workers()
        scheduler.STATE.whisper_loaded = False
        scheduler.STATE.uvr_loaded = False
        time.sleep(0.2)
        mem_after = _read_reclamation_memory_snapshot()
        logger.info(
            "[Engine] Reclamation complete. Memory: %s -> %s (Delta: %s, Released: %d Whisper, %d UVR)",
            _format_reclamation_memory(mem_before),
            _format_reclamation_memory(mem_after),
            _format_reclamation_delta(mem_before, mem_after),
            whisper_count,
            uvr_count,
        )


def increment_active_session():
    """Tracks active session count."""
    _LIFECYCLE_STATE["last_activity"] = time.time()
    scheduler.increment_active_session()
    cancel_idle_cleanup()


def decrement_active_session():
    """Tracks active session count and unloads if idle."""
    _LIFECYCLE_STATE["last_activity"] = time.time()
    scheduler.decrement_active_session()
    current_active = scheduler.STATE.active_sessions
    logger.debug("[Engine] Session decrement. Active sessions remaining: %d", current_active)
    if current_active == 0:
        if config.MODEL_IDLE_TIMEOUT > 0:
            _schedule_idle_cleanup()
        elif config.AGGRESSIVE_OFFLOAD:
            unload_models()


def wait_for_priority():
    """Handles priority task synchronization."""
    scheduler.wait_for_priority()


def check_preemption():
    """Public wrapper for tests and preemption hooks."""
    return _check_preemption()


def cancel_idle_cleanup():
    """Public wrapper for tests and lifecycle hooks."""
    return _cancel_idle_cleanup()
