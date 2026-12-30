"""
ASR Transcription Routes for HolyWhisper
"""

import json
import logging
import os
import time
import urllib.parse
from typing import Any, Optional, TypedDict

from fastapi import APIRouter, File, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse

from modules.api.support import film_window, job_threads, layout_words, openai_answers
from modules.api.support import request_utils as routes_utils
from modules.api.support.local_path import normalize_bazarr_request_params
from modules.api.support.readable_json import ReadableJSONResponse, readable
from modules.api.support.translation_guard import checked_for_translation
from modules.core import config_paths, config_short_first, languages, utils
from modules.inference import scheduler
from modules.inference.engines.worker_channel import WorkerTimeoutError
from modules.inference.pipeline import language_detection, selective_isolation, speech_starts
from modules.inference.runtime import model_manager
from modules.inference.runtime.concurrency import _check_preemption
from modules.inference.scheduler import abandoned

router = APIRouter(tags=["Transcription"])
logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

type ApiError = tuple[str, int]
type QueryParams = dict[str, str]
type FormData = dict[str, Any]


class RequestParams(TypedDict, total=False):
    """Normalized request parameters accepted by transcription routes."""

    task: str
    language: Optional[str]
    output_format: str
    initial_prompt: Optional[str]
    subtitle_highlight_words: bool
    vad_filter: bool
    word_timestamps: bool
    force_transcription: Optional[bool]
    clean_audio: Optional[bool]
    selective_isolation: Optional[float]
    sung_lines: Optional[str]
    max_line_width: Optional[int]
    max_line_count: Optional[int]


class TranscriptionPerformance(TypedDict, total=False):
    """Performance metrics emitted for a transcription request."""

    queue_sec: float
    isolation_sec: float
    inference_sec: float


class TranscriptionResult(TypedDict, total=False):
    """Structured transcription response payload metadata."""

    language: str
    video_duration_sec: float
    performance: TranscriptionPerformance


@router.get("/asr")
def transcribe_status() -> Response:
    """Check ASR engine status."""
    status_str = "ready" if model_manager.is_engine_initialized() else "not_ready"
    return Response(content=status_str, media_type="text/plain")


@router.post("/asr")
@router.post("/v1/audio/transcriptions")
@router.post("/v1/audio/translations")
async def transcribe(
    request: Request,
    local_path: Optional[str] = Query(None),
    audio_file: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
) -> Response:
    """
    High-Precision Audio Transcription (ASR)
    ---
    Convert speech to text with hardware acceleration (OpenAI Compatible).
    """
    utils.THREAD_CONTEXT.reset()
    if not model_manager.is_engine_initialized():
        return JSONResponse(content={"error": "Model not loaded"}, status_code=503)

    model_manager.increment_active_session()
    try:
        form_data = await routes_utils.parse_form_data(request)
        params = get_request_params(request, form_data)
        resolved_local_path, uploaded_file = await film_window.resolve_source(local_path, audio_file, file, form_data, request)

        start_time = time.time()
        video_file = routes_utils.extract_video_file(form_data, request)
        filename = routes_utils.get_display_name_early(resolved_local_path, uploaded_file, video_file)
        task_type = _resolve_task_type(params)
        _log_task_start(task_type, params)
        worker_context = _build_worker_context(request, params, resolved_local_path)

        result, source_path, err = await abandoned.run(
            request,
            lambda: _perform_transcription_task(
                params,
                task_type,
                resolved_local_path,
                uploaded_file,
                filename,
                video_file=video_file,
                worker_context=worker_context,
            ),
            limiter=job_threads.TRANSCRIPTIONS,
        )
        if err:
            return JSONResponse(content={"error": err[0]}, status_code=err[1])

        source_path = film_window.subtitle_path(uploaded_file, source_path)
        stats = {"total": time.time() - start_time}
        answer = build_response(result, params, stats, source_path, start_time, openai=openai_answers.serves(request.url.path))
        return film_window.finish_answer(uploaded_file, answer)
    except _ANY_EXCEPTION as e:
        return routes_utils.error_response(e)
    finally:
        await routes_utils.cleanup_files_shielded()
        model_manager.decrement_active_session()


def _build_worker_context(
    request: Request,
    params: RequestParams,
    resolved_local_path: Optional[str],
) -> dict[str, Any]:
    """Capture request metadata for worker-thread task registration and history."""
    sanitized_params = normalize_bazarr_request_params(dict(params))
    if resolved_local_path:
        sanitized_params["local_path"] = resolved_local_path
    return {
        "caller_info": routes_utils.shown_fields(
            {
                "ip": request.client.host if request.client else "127.0.0.1",
                "user_agent": request.headers.get("User-Agent", "Unknown"),
            }
        ),
        "request_json": routes_utils.shown_fields(sanitized_params),
        "endpoint": request.url.path,
        "clean_audio": params.get("clean_audio"),
        "selective_isolation": params.get("selective_isolation"),
        "input_flags": getattr(utils.THREAD_CONTEXT, "input_flags", None),
        "audio_source_mode": getattr(utils.THREAD_CONTEXT, "audio_source_mode", None),
    }


def _apply_worker_context(worker_context: dict[str, Any]) -> None:
    utils.THREAD_CONTEXT.caller_info = worker_context["caller_info"]
    utils.THREAD_CONTEXT.request_json = worker_context["request_json"]
    utils.THREAD_CONTEXT.endpoint = worker_context["endpoint"]
    utils.THREAD_CONTEXT.clean_audio = worker_context["clean_audio"]
    utils.THREAD_CONTEXT.selective_isolation = worker_context.get("selective_isolation")
    utils.THREAD_CONTEXT.input_flags = worker_context.get("input_flags")
    utils.THREAD_CONTEXT.audio_source_mode = worker_context.get("audio_source_mode")


def _perform_transcription_task(
    params: RequestParams,
    task_type: str,
    local_path: Optional[str],
    audio_file: Optional[UploadFile],
    filename: str,
    *,
    video_file: Optional[str] = None,
    worker_context: dict[str, Any],
) -> tuple[Optional[TranscriptionResult], Optional[str], Optional[ApiError]]:
    """Inner logic for transcription execution."""
    _apply_worker_context(worker_context)
    with model_manager.early_task_registration(task_type=task_type, filename=filename):
        routes_utils.log_audio_source_mode(worker_context)
        try:
            source_path, init_err = _initialize_transcription_context(local_path, audio_file, task_type, video_file)
            if init_err:
                msg, code = init_err
                model_manager.record_task_failure(msg, code, context="ASR")
                return None, None, init_err

            clean_wav, err = _get_transcription_source(
                source_path,
                language=params.get("language"),
                apply_stream_alignment=(audio_file is None),
            )
            if err:
                msg, code = err
                model_manager.record_task_failure(msg, code, context="ASR")
                return None, source_path, err
            _mark_short(clean_wav)

            # Normalize only here, not in params: stream alignment must keep the caller's
            # exact spelling ("eng", "en-US") because _select_audio_stream_index does its
            # own substring matching against the container's stream tags.
            requested_lang = _normalize_language(params.get("language"))
            lang = _detect_lang_for_transcription(requested_lang, source_path, clean_wav)
            # The caller's intent, not the resolved value: _detect_lang_for_transcription may
            # already have filled `lang` in, and an engine cannot tell a detected language from
            # a demanded one.
            result = _run_transcription(params, source_path, clean_wav, lang, requested_lang is None)

            if result:
                model_manager.update_task_metadata(result=result)
            return result, source_path, None
        except Exception as e:
            model_manager.record_task_failure(str(e), getattr(e, "status_code", 500), context="ASR")
            raise e


def _mark_short(clean_wav: str) -> None:
    """Let this job go ahead of waiting films if its audio is short, measured here and not taken from the client."""
    if config_short_first.SHORT_REQUESTS_FIRST == "queue":
        scheduler.update_task_metadata(short=0 < utils.get_audio_duration(clean_wav) <= config_short_first.SHORT_REQUEST_MAX_SEC)


def _get_transcription_source(
    source_path: str,
    *,
    language: Optional[str] = None,
    apply_stream_alignment: bool = False,
) -> tuple[Optional[str], Optional[ApiError]]:
    return routes_utils.get_clean_wav_or_error(
        source_path,
        language=language,
        apply_stream_alignment=apply_stream_alignment,
    )


def _initialize_transcription_context(
    local_path: Optional[str],
    audio_file: Optional[UploadFile],
    task_type: str,
    video_file: Optional[str] = None,
) -> tuple[Optional[str], Optional[ApiError]]:
    source_path, _, err = routes_utils.initialize_task_context(local_path, audio_file, is_priority=False, video_file=video_file)
    if err:
        return None, err
    model_manager.update_task_progress(None, f"{task_type} Initializing")
    _check_preemption()
    return source_path, None


def _detect_lang_for_transcription(
    lang: Optional[str],
    source_path: str,
    clean_wav: Optional[str],
) -> Optional[str]:
    """Detect the language up front, unless vocal separation is going to run.

    When separation is enabled, run_transcription detects *after* isolating the vocals:
    the detector then sees the same separated audio the decoder does, only one UVR pass
    happens instead of two (the montage no longer needs its own), and the dashboard stops
    showing "Vocal Separation" after "Language Detection".
    """
    if not lang and model_manager.will_isolate_vocals():
        return None
    detection_target = clean_wav if clean_wav else source_path
    with scheduler.takes_unit_again():
        return _detect_lang_if_needed(lang, detection_target)


def _run_transcription(
    params: RequestParams,
    source_path: str,
    clean_wav: Optional[str],
    lang: Optional[str],
    auto_detected: bool,
) -> TranscriptionResult:
    _check_preemption()
    target_audio = clean_wav if clean_wav else source_path
    return model_manager.run_transcription(
        target_audio,
        lang,
        params["task"],
        auto_detected=auto_detected,
        initial_prompt=params.get("initial_prompt"),
        vad_filter=params.get("vad_filter", True),
        word_timestamps=params.get("word_timestamps", False),
        force_transcription=params.get("force_transcription"),
    )


def get_request_params(request: Request, form_data: FormData) -> RequestParams:
    """Extract parameters from request."""
    query_params: QueryParams = dict(request.query_params)
    params = _build_base_request_params(request, query_params, form_data)
    _apply_prompt_and_format_flags(params, query_params, form_data)
    _apply_subtitle_layout_params(params, query_params, form_data)
    _request_words_for_layout(params)
    return params


def _request_words_for_layout(params: RequestParams) -> None:
    """Ask the engine for word timings when the server will lay the subtitles out.

    A segment split into several cues is then timed from its words, not from each cue's
    share of the characters. Bazarr never asks for words itself. Only SRT/VTT without
    ``max_line_width`` qualifies, an explicit ``word_timestamps=false`` is kept, and an
    engine that cannot give words falls back to the character share, as it always did.
    """
    if params.get("word_timestamps") is None:
        params["word_timestamps"] = layout_words.wanted(params, _normalize_output_format(params.get("output_format", "srt")))


def _build_base_request_params(
    request: Request,
    query_params: QueryParams,
    form_data: FormData,
) -> RequestParams:
    language = _pick_first(query_params, form_data, ["language", "source_lang"])
    params = {
        "task": _pick_first(query_params, form_data, ["task"], "transcribe"),
        "language": language if isinstance(language, str) else None,  # a JSON body can hold anything
        "output_format": openai_answers.requested_format(
            request.url.path, _pick_first(query_params, form_data, ["response_format", "output"])
        ),
    }
    if "/translations" in request.url.path:
        params["task"] = "translate"
    return checked_for_translation(params)


def _normalize_language(language: Optional[str]) -> Optional[str]:
    """Drop an unsupported language code so the request auto-detects instead of failing.

    Engines disagree on unknown codes: the Intel engine logs and falls back to
    auto-detection, while CTranslate2 raises ``ValueError: 'xx' is not a valid language
    code`` and turns the request into a 500. On a hybrid host the same request can land
    on either unit, so the behaviour is settled before dispatch rather than left to whichever engine happens to receive it.

    Applies to the ASR path only. Stream alignment keeps the caller's spelling verbatim
    -- Bazarr sends "eng"/"en-US"/"EN" and stream matching does its own truncation
    against the container's tags.
    """
    if not language:
        return language
    code = languages.supported_code(language)
    if code is None:
        # The rejected value is not logged: it is request text (log injection, S5145).
        logger.warning("[ASR] Ignoring an unsupported language code; falling back to auto-detection.")
    return code


def _apply_prompt_and_format_flags(
    params: RequestParams,
    query_params: QueryParams,
    form_data: FormData,
) -> None:
    params["initial_prompt"] = _pick_first(query_params, form_data, ["initial_prompt", "prompt"])
    params["subtitle_highlight_words"] = _parse_subtitle_highlight(query_params, form_data)
    params["vad_filter"] = _parse_bool_param(query_params, form_data, "vad_filter", True)
    # None until settled: an explicit false must stay false (see _request_words_for_layout).
    params["word_timestamps"] = _parse_bool_param(query_params, form_data, "word_timestamps", None)
    # None means "the deployment's ASR_FORCE_TRANSCRIPTION"; a request may turn it either way.
    params["force_transcription"] = _parse_bool_param(query_params, form_data, "force_transcription", None)
    clean_audio = _parse_bool_param(query_params, form_data, "clean_audio", None)
    if clean_audio is None:
        clean_audio = _parse_bool_param(query_params, form_data, "vocal_separation", None)
    if clean_audio is None:
        clean_audio = _parse_bool_param(query_params, form_data, "enable_vocal_separation", None)
    params["clean_audio"] = clean_audio
    params["selective_isolation"] = selective_isolation.from_request(_pick_first(query_params, form_data, ["selective_isolation"]))
    params["sung_lines"] = _pick_first(query_params, form_data, ["sung_lines"])
    if params["subtitle_highlight_words"]:
        params["word_timestamps"] = True


def _apply_subtitle_layout_params(
    params: RequestParams,
    query_params: QueryParams,
    form_data: FormData,
) -> None:
    params["max_line_width"] = _parse_int_param(query_params, form_data, "max_line_width", None)
    params["max_line_count"] = _parse_int_param(query_params, form_data, "max_line_count", None)


def _parse_subtitle_highlight(query_params: QueryParams, form_data: FormData) -> bool:
    val = (
        query_params.get("subtitle_highlight_words")
        or query_params.get("SUBTITLE_HIGHLIGHT_WORDS")
        or form_data.get("subtitle_highlight_words")
        or form_data.get("SUBTITLE_HIGHLIGHT_WORDS")
    )
    return config_paths.switch_word(val) is True if val else config_paths.bool_env("SUBTITLE_HIGHLIGHT_WORDS", False)


def _pick_first(
    query_params: QueryParams,
    form_data: FormData,
    keys: list[str],
    default: Optional[str] = None,
) -> Optional[str]:
    for key in keys:
        value = query_params.get(key)
        if value not in (None, ""):
            return value
        value = form_data.get(key)
        if value not in (None, ""):
            return value
    return default


def _parse_bool_param(query_params: QueryParams, form_data: FormData, key: str, default: Optional[bool]) -> Optional[bool]:
    val = query_params.get(key)
    if val in (None, ""):
        val = form_data.get(key)
    if val in (None, ""):
        return default
    return config_paths.switch_word(val) is True


def _parse_int_param(
    query_params: QueryParams,
    form_data: FormData,
    key: str,
    default: Optional[int],
) -> Optional[int]:
    val = query_params.get(key) or form_data.get(key)
    if not val:
        return default
    try:
        return int(val)
    except (ValueError, TypeError, OverflowError):  # a JSON body can hold Infinity
        return default


def _detect_lang_if_needed(lang: Optional[str], path: str) -> Optional[str]:
    """Run voting language detection on the provided audio path if no language was specified.

    This is called on the post-FFmpeg normalised WAV (when available) so that
    the detector operates on clean, standardised audio rather than the raw
    source upload, improving identification accuracy before vocal separation begins.
    """
    if not lang:
        _check_preemption()
        model_manager.update_task_progress(0, "Language Detection")
        logger.info("[LD] Running language detection on post-FFmpeg audio")
        logger.debug("[LD] Post-FFmpeg audio: %s", path)
        try:
            with scheduler.stage_only():
                res = language_detection.run_voting_detection(path, model_manager)
        except WorkerTimeoutError as exc:  # the worker starts again for the film itself, and finds the language with it
            logger.warning("[LD] The card stopped answering, so the language is left to the transcription: %s", exc)
            return None
        loggable = {k: v for k, v in res.items() if k != "logs"}
        logger.info("LD Response JSON: %s", json.dumps(loggable, ensure_ascii=False, indent=None))
        return _language_to_write_in(res.get("detected_language"))
    return lang


def _language_to_write_in(detected: Optional[str]) -> Optional[str]:
    """English where no speech was heard: left without a language, the decoder would take one from music or noise."""
    return "en" if detected == language_detection.UNKNOWN_LANGUAGE else detected


def build_response(
    result: Optional[TranscriptionResult],
    params: RequestParams,
    stats: dict[str, float],
    path: str,
    start: float,
    *,
    openai: bool = False,
) -> Response:
    """Format final response. ``openai`` gives a JSON answer in OpenAI's shape."""
    if not isinstance(result, dict) or not result:
        return JSONResponse(content={"error": "Transcription failed: no result produced"}, status_code=500)

    _fill_response_stats(stats, result, start)
    _log_completion(params, stats, result)
    fmt = _normalize_output_format(params.get("output_format", "srt"))

    if fmt == "json":
        return ReadableJSONResponse(content=openai_answers.json_answer(result, params) if openai else result)

    content = _generate_formatted_content(result, params, fmt)
    return _build_file_attachment_response(content, result, params, path, fmt)


def _fill_response_stats(stats: dict[str, float], result: TranscriptionResult, start: float) -> None:
    stats["total"] = time.time() - start
    stats["video_dur"] = result.get("video_duration_sec", 0.0)
    stats["language"] = result.get("language")


def _log_completion(params: RequestParams, stats: dict[str, float], result: TranscriptionResult) -> None:
    perf = result.get("performance", {})
    task_type = "TRANSLATE" if params.get("task") == "translate" else "TRANSCRIBE"
    video_dur = stats.get("video_dur", 0.0)
    total_dur = stats.get("total", 0.0)
    speed = video_dur / total_dur if total_dur > 0 else 0.0

    logger.info(
        "ASR Completed | Type: %s | Lang: %s | Video: %s | Total: %s | Speed: %.2fx | Queue: %s | Isolation: %s | Inference: %s",
        task_type,
        stats["language"],
        utils.format_duration(video_dur),
        utils.format_duration(total_dur),
        speed,
        utils.format_duration(perf.get("queue_sec", 0)),
        utils.format_duration(perf.get("isolation_sec", 0)),
        utils.format_duration(perf.get("inference_sec", 0)),
    )


_OUTPUT_FORMAT_ALIASES = {
    # OpenAI's documented `response_format` values for /v1/audio/transcriptions
    # and /v1/audio/translations map onto our internal format names.
    "text": "txt",
    "verbose_json": "json",
}


#: Canonical formats map to themselves, so the normalized value is always one of these
#: constants and never the caller's own string (which is also what makes it safe to log).
_CANONICAL_OUTPUT_FORMATS = {fmt: fmt for fmt in ("json", "vtt", "txt", "tsv", "srt")}


def _normalize_output_format(output_format: str) -> str:
    fmt = str(output_format or "srt").lower()
    fmt = _OUTPUT_FORMAT_ALIASES.get(fmt, fmt)
    return _CANONICAL_OUTPUT_FORMATS.get(fmt, "srt")


def _resolve_task_type(params: RequestParams) -> str:
    return "Translation" if params.get("task") == "translate" else "Transcription"


# Supported code -> the same code, as a constant. The log line looks the request's
# language up here, so a request can only ever put one of these strings into the log.
_LOGGABLE_LANGUAGES = {code: code for code in languages.LANGUAGES}


def _log_task_start(task_type: str, params: RequestParams) -> None:
    # Both values come from the request and are logged only as members of a closed set
    # (log injection, pythonsecurity:S5145): the normalized format, and the language's
    # canonical code as dispatch resolves it -- anything unsupported logs "unrecognized".
    requested = params.get("language")
    code = languages.supported_code(str(requested)) if requested else None
    language = _LOGGABLE_LANGUAGES.get(code or "", "unrecognized") if requested else "auto-detect"
    logger.info(
        "    Task: %s | Format: %s | Lang: %s",
        task_type.upper(),
        _normalize_output_format(params.get("output_format", "srt")).upper(),
        language,
    )


def _generate_formatted_content(result: dict[str, Any], params: RequestParams, fmt: str) -> str:
    if fmt == "vtt":
        return utils.generate_vtt(
            layout_words.with_corrected_starts(result, params, fmt),
            max_line_width=params.get("max_line_width"),
            max_line_count=params.get("max_line_count"),
            highlight_words=params.get("subtitle_highlight_words", False),
            default_layout=True,
            speech_starts=speech_starts.times(),
        )
    if fmt == "txt":
        return utils.generate_txt(result)
    if fmt == "tsv":
        return utils.generate_tsv(result)
    return utils.generate_srt(
        layout_words.with_corrected_starts(result, params, fmt),
        max_line_width=params.get("max_line_width"),
        max_line_count=params.get("max_line_count"),
        highlight_words=params.get("subtitle_highlight_words", False),
        default_layout=True,
        speech_starts=speech_starts.times(),
    )


#: What a file name in a header may have. The web server refuses a header with a control character.
_HEADER_CHARACTERS = "".join(char for char in map(chr, range(32, 127)) if char != '"')


def _build_file_attachment_response(content: str, result: dict, params: dict, path: str, fmt: str) -> Response:
    subtitle_lang = result.get("language") or params.get("language") or "en"
    fname = readable(os.path.splitext(os.path.basename(path))[0])
    ascii_filename = "".join(filter(_HEADER_CHARACTERS.__contains__, f"{fname}.{subtitle_lang}-ai.{fmt}"))
    if not ascii_filename.strip():
        ascii_filename = f"transcription.{subtitle_lang}-ai.{fmt}"
    quoted_filename = urllib.parse.quote(f"{fname}.{subtitle_lang}-ai.{fmt}")
    headers = {"Content-Disposition": f"attachment; filename=\"{ascii_filename}\"; filename*=UTF-8''{quoted_filename}"}
    return Response(content=content, media_type="text/plain", headers=headers)
