"""
Utility Helper Functions for HolyWhisper
"""

import importlib
import json
import logging
import os
import re
import time
import unicodedata
from typing import Optional

from modules.core import center_channel, config, languages, process_exec, source_read, temp_sweep
from modules.core.source_read import SourceReadError, stop_on_read_error

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

#: Mirrors real Bazarr's own encode_audio_stream()/get_audio_delay() threshold: ignore
#: delays smaller than 20ms (close to 1 frame at 60fps) to avoid unnecessary filtering.
_STREAM_ALIGNMENT_SYNC_THRESHOLD_MS = 20


class NoTempSpaceError(RuntimeError):
    """The temp folder and the disk are both full, so there's no converted sound. The film is fine."""


def run_ffmpeg_standardization(
    source_path,
    output_path,
    duration,
    ffmpeg_env,
    *,
    input_flags=None,
    flags=None,
    yield_cb=None,
    stream_index=None,
    delay_filter=None,
):
    """Execute FFmpeg command with progress tracking."""
    cfg = ffmpeg_env["cfg"]
    thread_context = ffmpeg_env["thread_context"]
    standard_ffmpeg_cond = ffmpeg_env["standard_ffmpeg_cond"]
    standard_ffmpeg_state = ffmpeg_env["standard_ffmpeg_state"]
    standard_audio_flags = ffmpeg_env["standard_audio_flags"]
    standard_normalization_filters = ffmpeg_env["standard_normalization_filters"]
    format_duration = ffmpeg_env["format_duration"]

    _ = cfg
    is_priority = getattr(thread_context, "is_priority", False)
    _mark_standard_ffmpeg_start(is_priority, standard_ffmpeg_cond, standard_ffmpeg_state)

    if input_flags is None:
        input_flags = getattr(thread_context, "input_flags", None)

    try:
        if flags is None:
            flags = standard_audio_flags
        command = _build_ffmpeg_standardization_cmd(
            source_path,
            output_path,
            flags,
            standard_normalization_filters,
            input_flags,
            stream_index=stream_index,
            delay_filter=delay_filter,
        )
        ffmpeg_timeout = _compute_ffmpeg_timeout(duration)
        _execute_ffmpeg_with_watchdog(command, duration, ffmpeg_timeout, format_duration, yield_cb=yield_cb)
    finally:
        _mark_standard_ffmpeg_end(is_priority, standard_ffmpeg_cond, standard_ffmpeg_state)


def _mark_standard_ffmpeg_start(is_priority: bool, standard_ffmpeg_cond, standard_ffmpeg_state):
    if is_priority:
        return
    with standard_ffmpeg_cond:
        standard_ffmpeg_state["count"] += 1
        logger.debug("[Prep] Incrementing standard FFmpeg count: %d", standard_ffmpeg_state["count"])


def _mark_standard_ffmpeg_end(is_priority: bool, standard_ffmpeg_cond, standard_ffmpeg_state):
    if is_priority:
        return
    with standard_ffmpeg_cond:
        standard_ffmpeg_state["count"] = max(0, standard_ffmpeg_state["count"] - 1)
        logger.debug("[Prep] Decrementing standard FFmpeg count: %d", standard_ffmpeg_state["count"])
        standard_ffmpeg_cond.notify_all()


def _build_ffmpeg_standardization_cmd(
    source_path,
    output_path,
    flags,
    standard_normalization_filters,
    input_flags=None,
    *,
    stream_index=None,
    delay_filter=None,
) -> list[str]:
    command = [
        "ffmpeg",
        "-threads",
        str(config.FFMPEG_THREADS),
        "-thread_queue_size",
        "2048",
        "-err_detect",
        "ignore_err",
        "-fflags",
        "+genpts+discardcorrupt",
        "-y",
        "-loglevel",
        "error",
        "-filter_threads",
        str(config.FFMPEG_THREADS),
    ]
    if config.FFMPEG_HWACCEL.lower() != "none":
        command.extend(["-hwaccel", config.FFMPEG_HWACCEL])
    input_args = []
    if input_flags:
        input_args.extend(input_flags)
    input_args.extend(["-i", source_path])
    # -map is an output-side arg (associated with the -i just added), never an input_flag --
    # set for server-resolved local_path/video_file sources (see
    # build_stream_alignment_directives), and for any encoded source the centre channel
    # applies to, so the stream probed for its layout is the stream decoded (center_channel.plan).
    centre, stream_index = _centre_plan(source_path, input_flags, stream_index, flags)
    output_args = ["-progress", "pipe:1"]
    if stream_index is not None:
        output_args.extend(["-map", f"0:{stream_index}"])
    af_value = _audio_filters(delay_filter, centre, standard_normalization_filters)
    command.extend(input_args + output_args + flags + ["-af", af_value, output_path])
    return command


def _audio_filters(delay_filter, centre, normalization) -> str:
    """The -af chain: delay, then the centre pan, then normalization.

    Delay/trim correction must run before loudness normalization on audio that hasn't been
    time-shifted yet -- mirrors Bazarr's own encode_audio_stream() filter ordering
    (f"adelay=...,{their_downstream_filter}").
    """
    return ",".join(part for part in (delay_filter, centre, normalization) if part)


def _centre_plan(source_path, input_flags, stream_index, flags) -> tuple[Optional[str], Optional[int]]:
    """The centre-channel pan (center_channel) and the stream to map, for a 1- or 2-channel output."""
    channels = _output_channels(flags)
    if channels not in (1, 2):
        return None, stream_index
    return center_channel.plan(source_path, input_flags, stream_index, stereo=channels == 2)


def _output_channels(flags) -> Optional[int]:
    """The ``-ac`` value in ``flags``, or None."""
    flags = list(flags or [])
    if "-ac" in flags and flags.index("-ac") + 1 < len(flags):
        try:
            return int(flags[flags.index("-ac") + 1])
        except ValueError:
            return None
    return None


def _probe_streams_and_packets(source_path: str) -> dict:
    """Single ffprobe call returning audio-stream metadata (index, language and title
    tags, and the comment, visual_impaired and default dispositions), the first ~30s of audio
    packet PTS data and the container's start time, mirroring real Bazarr's own combined
    ffprobe invocation. Returns {} on any failure but a folder's (source_read) -- callers must treat
    that as "no alignment data available" and fall back to today's unmodified behavior."""
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-read_intervals",
            "%+30",
            "-show_entries",
            "stream=index:stream_tags=language,title:stream_disposition=comment,visual_impaired,default:packet=stream_index,pts_time"
            ":format=start_time",
            "-of",
            "json",
            source_path,
        ]
        return json.loads(source_read.look_patiently(lambda seconds: process_exec.check_output_text(cmd, timeout=seconds), source_path, 10))
    except SourceReadError:
        raise
    except _ANY_EXCEPTION as exc:
        logger.debug("[Stream] ffprobe failed for %s: %s", source_path, exc)
        return {}


def _stream_language_matches(stream: dict, target_language: str) -> bool:
    """Whether the tag names ``target_language``: by code ("ger" is "de"), or by its two letters for a tag not in the table."""
    tag = str(stream.get("language") or "").lower()
    code = languages.supported_code(tag)
    if code:
        wanted = languages.supported_code(target_language) or target_language[:2].lower()
        return code == wanted or {code, wanted} == {"no", "nn"}  # two ways to write Norwegian, one spoken language
    return target_language[:2].lower() in tag


def _fold(text: str) -> str:
    """Small letters without accents, and Korean letters and Japanese marks taken apart, so two spellings of a word are the same."""
    return re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFKD", text.casefold()))


#: Whole words in a track title that mark something other than the film's dialogue: commentary, audio
#: description, an isolated score. Without accents ("й" is "и") or a leading "audio" (_title_is_dialogue drops both).
_NOT_DIALOGUE = frozenset(
    "comment comments commentary commentaries comentary commentay commetary description descriptions descriptive described visually ad dvs "
    "isolated commentaire commentaires comentario comentarios descripcion descripcio commento commenti descrizione descricao "
    "kommentar kommentare kommentarer regiekommentar deskription horfilm horfilmfassung commentaar descriptie "
    "synstolkning synstolking synstolket syntolkning syntolkad kommentti kommentit kommenttiraita kuvailutulkkaus "
    "komentarz komentarze deskrypcja komentar komentare popis popisy opis descriere deskripsi perihalan betimleme περιγραφη "
    "комментарии тифлокомментарии коментар тифлокоментар тифлокоментування аудиодескрипция аудіоопис "
    "isolierte isolee isolata aislada isolada".split()
)
#: These count anywhere in the title: languages without spaces between words, names of two or three words, scripts whose vowel signs
#: would cut a word apart, and two words that only say it together with their "audio".
_NOT_DIALOGUE_ANYWHERE = tuple(
    _fold(words)
    for words in (
        *"コメンタリー 音声解説 音声ガイド 코멘터리 음성해설 화면해설 评论 評論 导评 音频描述 口述影像 บรรยายภาพ audionarracio audiobook".split(),
        *("음성 설명", "화면 해설", "ऑडियो जानकारी", "mô tả âm thanh", "תיאור קולי", "الوصف الصوتي"),
    )
)


def _title_is_dialogue(title: str) -> bool:
    """Whether no word of the title is one of the above."""
    plain = _fold(title)
    words = {word.removeprefix("audio") for word in re.findall(r"[^\W\d_]+", plain)}
    return words.isdisjoint(_NOT_DIALOGUE) and not any(word in plain for word in _NOT_DIALOGUE_ANYWHERE)


def _is_dialogue(stream: dict, only_default: bool) -> bool:
    """False for a commentary or audio-description track: by its dispositions first, then by its title."""
    if stream.get("comment") or stream.get("visual_impaired"):
        return False
    return only_default or _title_is_dialogue(str(stream.get("title") or ""))


def _find_matching_stream(streams: list[dict], target_language: str) -> dict | None:
    """The language's best track: dialogue first, then the default, then file order."""
    matches = [stream for stream in streams if _stream_language_matches(stream, target_language)]
    # Many files flag every track as default, so the flag outranks a title only when one track has it.
    one_default = sum(bool(stream.get("default")) for stream in matches) == 1

    def rank(stream: dict) -> tuple[bool, ...]:
        default = bool(stream.get("default"))
        return not _is_dialogue(stream, default and one_default), not default

    return min(matches, key=rank, default=None)


def _select_audio_stream_index(streams: list[dict], target_language: str | None) -> int | None:
    """Pick the audio stream whose language tag matches the target language (_stream_language_matches),
    skipping a commentary or audio-description track when another track matches.
    Returns None (no -map, ffmpeg's own default stream selection) when there's no target
    language or no match -- deliberately does NOT fall back to streams[0], since that
    changes nothing from ffmpeg's implicit default."""
    if not streams or not target_language:
        return None
    match = _find_matching_stream(streams, str(target_language))
    return match.get("index") if match else None


def _extract_audio_streams(probe_result: dict) -> list[dict]:
    streams = probe_result.get("streams") or []
    return [_stream_facts(s) for s in streams]


def _stream_facts(stream: dict) -> dict:
    tags, disposition = stream.get("tags") or {}, stream.get("disposition") or {}
    return {
        "index": stream.get("index"),
        "language": tags.get("language"),
        "title": tags.get("title"),
        "default": bool(disposition.get("default")),
        "comment": bool(disposition.get("comment")),
        "visual_impaired": bool(disposition.get("visual_impaired")),
    }


def _packet_matches_stream(packet: dict, stream_index: int | None) -> bool:
    return stream_index is None or packet.get("stream_index") == stream_index


def _parse_pts(pts) -> float | None:
    try:
        return float(pts) if pts is not None else None
    except (TypeError, ValueError):
        return None


def _first_packet_pts_for_stream(probe_result: dict, stream_index: int | None) -> float | None:
    packets = probe_result.get("packets") or []
    packet = next((p for p in packets if _packet_matches_stream(p, stream_index)), None)
    return _parse_pts(packet.get("pts_time")) if packet else None


def _seconds_after_start(pts: float, probe_result: dict) -> float:
    """``pts`` counted from the container's start time, as ffmpeg and Bazarr count it: a .ts clock starts at 1.4 s, or hours in."""
    start = _parse_pts((probe_result.get("format") or {}).get("start_time")) or 0.0
    # ffprobe gives microseconds, so rounding to them drops only what the subtraction adds.
    return round(pts - start, 6)


def _delay_filter_for_ms(delay_ms: int) -> str | None:
    """Audio that starts late gets silence via adelay, as in Bazarr's encode_audio_stream().
    Delays within the sync threshold are left uncorrected.

    Audio that starts early isn't trimmed, unlike there: ffmpeg has already left out what the
    file marks as not played, and it moves any other early start to zero. Trimming after that
    cut off sound that is heard, and every subtitle came early by as much."""
    if delay_ms > _STREAM_ALIGNMENT_SYNC_THRESHOLD_MS:
        # all=1 applies the delay to every channel regardless of channel count --
        # a hardcoded two-value "delay|delay" form only covers stereo and silently
        # leaves extra channels on a multi-channel source (e.g. 5.1) undelayed.
        return f"adelay={delay_ms}:all=1"
    return None


def _should_skip_delay_probe(stream_index: int | None, streams: list[dict]) -> bool:
    """With multiple audio streams and no explicit selection, the "first packet" in
    the interleaved probe output could belong to any of them -- computing a delay
    from it and applying that delay to the whole (ffmpeg-default-track) output
    would silently mis-align a stream we never actually measured."""
    return stream_index is None and len(streams) > 1


def build_stream_alignment_directives(source_path: str, target_language: str | None) -> tuple[int | None, str | None]:
    """Replicate real Bazarr's client-side audio-track selection + delay correction
    (subliminal_patch/providers/whisperai.py's get_audio_delay/encode_audio_stream),
    server-side, for a raw local media file we're about to FFmpeg-process ourselves.

    Returns (stream_index_to_map, delay_filter) -- either or both may be None, meaning
    "no adjustment", which produces a byte-for-byte identical ffmpeg command to today's.
    A folder that fails raises SourceReadError: the job would take the wrong track. Any other
    probing failure degrades silently to (None, None)."""
    try:
        probe_result = _probe_streams_and_packets(source_path)
        streams = _extract_audio_streams(probe_result)
        stream_index = _select_audio_stream_index(streams, target_language)
        if _should_skip_delay_probe(stream_index, streams):
            return None, None
        pts = _first_packet_pts_for_stream(probe_result, stream_index)
        if pts is None:
            return stream_index, None
        delay_ms = int(_seconds_after_start(pts, probe_result) * 1000)
        return stream_index, _delay_filter_for_ms(delay_ms)
    except SourceReadError:
        raise
    except _ANY_EXCEPTION:
        return None, None


def _compute_ffmpeg_timeout(duration: float) -> float:
    return max(300.0, duration * 5.0) if duration > 0 else 300.0


def _execute_ffmpeg_with_watchdog(command, duration, ffmpeg_timeout, format_duration, yield_cb=None):
    progress_state = {
        "last_logged_pct": -10.0,
        "last_stage_pct": -1,
        "final_speed": "N/A",
        "last_yield_time": 0.0,
    }

    def _on_line(line: str):
        progress_state["no_space"] = progress_state.get("no_space") or line.rstrip().endswith(process_exec.FULL)
        stop_on_read_error(line)
        _update_ffmpeg_progress_state(line, duration, format_duration, progress_state, yield_cb=yield_cb)

    try:
        process_exec.run_stream(command, timeout=ffmpeg_timeout, on_line=_on_line)
        logger.info("[Prep] FFmpeg finished | Speed: %s", progress_state["final_speed"])
    except process_exec.CommandTimeoutError as exc:
        logger.warning("[Prep] FFmpeg execution exceeded timeout (%.1fs).", ffmpeg_timeout)
        raise RuntimeError(f"FFmpeg standardization timed out after {ffmpeg_timeout}s") from exc
    except process_exec.CommandExecutionError as exc:
        # Out of space is the caller's to judge: it converts again on disk, and logs the error if that fails too.
        no_space = bool(progress_state.get("no_space"))
        level = logging.WARNING if no_space else logging.ERROR
        logger.log(level, "[Prep] FFmpeg failed execution: %s (stderr: %s)", exc, getattr(exc, "stderr", ""), exc_info=not no_space)
        space = " (No space left)" if no_space else ""
        raise RuntimeError(f"FFmpeg failed with return code {exc.returncode}{space}") from exc


def _update_ffmpeg_progress_state(line, duration, format_duration, state: dict, yield_cb=None):
    state["final_speed"] = _parse_ffmpeg_speed_line(line, state["final_speed"])
    if "out_time_ms=" not in line:
        return
    if duration > 0:
        stage_pct, logged_pct = _handle_duration_progress(
            line,
            duration,
            (state["last_stage_pct"], state["last_logged_pct"]),
            format_duration,
            yield_cb,
        )
        state["last_stage_pct"] = stage_pct
        state["last_logged_pct"] = logged_pct
        return
    state["last_yield_time"] = _yield_periodically_without_duration(state["last_yield_time"], yield_cb)


def _handle_duration_progress(line, duration, pct_state, format_duration, yield_cb):
    """Parse time progress and publish updates when duration is available."""
    last_stage_pct, last_logged_pct = pct_state
    try:
        time_ms = int(line.split("=")[1].strip())
        time_sec = time_ms / 1000000.0
        pct = (time_sec / duration) * 100
        new_stage_pct = _publish_ffmpeg_stage_if_needed(pct, last_stage_pct, yield_cb)
        new_logged_pct = _log_ffmpeg_progress_if_needed(pct, last_logged_pct, time_sec, duration, format_duration)
        return new_stage_pct, new_logged_pct
    except (ValueError, IndexError):
        return last_stage_pct, last_logged_pct


def _publish_ffmpeg_stage_if_needed(pct: float, last_stage_pct: float, yield_cb=None):
    pct_int = max(0, min(100, int(pct)))
    if pct_int < last_stage_pct + 5:
        return last_stage_pct
    _update_scheduler_ffmpeg_stage(pct_int)
    _run_optional_yield(yield_cb)
    return pct_int


def _update_scheduler_ffmpeg_stage(pct_int: int):
    try:
        # In the isolated UVR worker the request's task lives in the API process: its separation
        # thread sets uvr_progress_sink, which relays the update there.
        utils = importlib.import_module("modules.core.utils")
        target = getattr(utils.THREAD_CONTEXT, "uvr_progress_sink", None) or importlib.import_module("modules.inference.scheduler")
        target.update_task_progress(None, f"FFmpeg ({pct_int}%)")
    except (ImportError, RuntimeError, AttributeError, ValueError, TypeError, KeyError):
        pass


def _log_ffmpeg_progress_if_needed(pct: float, last_logged_pct: float, time_sec: float, duration: float, format_duration):
    if pct - last_logged_pct < 10:
        return last_logged_pct
    logger.info(
        "[Prep] FFmpeg Status: %5.1f%% | %s / %s",
        pct,
        format_duration(time_sec),
        format_duration(duration),
    )
    return pct


def parse_ffmpeg_progress(process, duration, format_duration, yield_cb=None):
    """Parse FFmpeg stdout for progress updates."""
    last_logged_pct = -10
    last_stage_pct = -1
    final_speed = "N/A"
    last_yield_time = 0.0
    while True:
        line = process.stdout.readline()
        if not line:
            break

        final_speed = _parse_ffmpeg_speed_line(line, final_speed)
        if "out_time_ms=" not in line:
            continue
        if duration > 0:
            last_stage_pct, last_logged_pct = _handle_duration_progress(
                line, duration, (last_stage_pct, last_logged_pct), format_duration, yield_cb
            )
        else:
            last_yield_time = _yield_periodically_without_duration(last_yield_time, yield_cb)
    return final_speed


def _parse_ffmpeg_speed_line(line: str, current_speed: str) -> str:
    if "speed=" not in line:
        return current_speed
    try:
        return line.split("=")[1].strip()
    except (ValueError, IndexError):
        return current_speed


def _yield_periodically_without_duration(last_yield_time: float, yield_cb=None) -> float:
    current_time = time.time()
    if current_time - last_yield_time >= 1.0:
        _run_optional_yield(yield_cb)
        return current_time
    return last_yield_time


def _run_optional_yield(yield_cb=None):
    if yield_cb:
        yield_cb()


def secure_remove(file_path):
    """Safely remove a file if it exists, ignoring errors."""
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except _ANY_EXCEPTION:
            pass


def get_pretty_model_name(model_path):
    """Convert technical model identifiers to human-readable names."""
    if not model_path:
        return "Unknown Engine"

    name = str(model_path).rstrip("/").rsplit("/", maxsplit=1)[-1]
    if name == "whisper":
        # The default large-v3's CTranslate2 folder: the cache's or the image's system_models.
        return "Whisper Large v3"

    # Common mappings (Sorted by specificity to avoid partial matches). Turbo comes first:
    # its ids contain "large-v3", and its OpenVINO and CTranslate2 cache folders
    # (whisper-openvino-turbo, whisper-turbo) would otherwise fall through to "whisper". Medium's
    # OpenVINO folder comes before large-v3's for the same reason.
    mappings = {
        "large-v3-turbo": "Whisper Large v3 Turbo",
        "whisper-openvino-turbo": "Whisper Large v3 Turbo",
        "whisper-turbo": "Whisper Large v3 Turbo",
        "faster-whisper-large-v3": "Whisper Large v3",
        "whisper-large-v3": "Whisper Large v3",
        "whisper-openvino-medium": "Whisper Medium",
        "whisper-openvino": "Whisper Large v3",
        "faster-whisper-medium": "Whisper Medium",
        "faster-whisper-small": "Whisper Small",
        "faster-whisper-base": "Whisper Base",
        "faster-whisper-tiny": "Whisper Tiny",
        "distil-large-v3": "Distil Large v3",
        "distil-medium": "Distil Medium",
        "distil-small": "Distil Small",
        "whisper-tiny": "Whisper Tiny",
        "whisper-base": "Whisper Base",
        "whisper-small": "Whisper Small",
        "whisper-medium": "Whisper Medium",
        "whisper-large": "Whisper Large",
        "UVR-MDX-NET-Inst_HQ_3.onnx": "Vocal Isolation HQ",
        "UVR-MDX-NET-Voc_FT.onnx": "Vocal Isolation FT",
        "silero_vad.onnx": "Silero VAD",
        "whisper": "Whisper Engine",
    }

    for key, pretty in mappings.items():
        if key in name:
            return pretty

    # Cleanup path and return (handle both dashes and underscores)
    return name.replace(".onnx", "").replace("_", " ").replace("-", " ").title()


def validate_audio(file_path):
    """Checks if the audio file is valid (exists and non-empty)."""
    if not file_path or not os.path.exists(file_path):
        return False
    if os.path.getsize(file_path) == 0:
        return False
    return True


def cleanup_old_logs(directory, days=7):
    """Delete the rotated logs in ``directory`` older than ``days`` days, and nothing else: the job history is in the same folder."""
    if not os.path.isdir(directory):
        return
    try:
        names = os.listdir(directory)
    except OSError as e:
        logger.warning("[System] Can't list the log folder, so old logs stay: %s", e)
        return
    cutoff = time.time() - (days * 86400)
    for name in names:
        if name.startswith("whisper_pro.log."):
            _prune_file_if_old(directory, name, cutoff)


def _prune_file_if_old(root: str, name: str, cutoff: float):
    file_path = os.path.join(root, name)
    try:
        if os.path.getmtime(file_path) < cutoff:
            os.remove(file_path)
            logger.debug("[System] Pruned old file: %s", name)
    except _ANY_EXCEPTION as e:
        logger.warning("[System] Failed to prune %s: %s", name, e)


def purge_temporary_assets(longest_job_sec: float = 0.0):
    """Remove the app's leftover files from both temp folders, never one a running job may hold.

    ``longest_job_sec`` is how long the oldest job or upload has been in: a file 6 h older than that is no job's.
    """
    folders = temp_sweep.with_stems(config.TEMP_DIR, config.PERSISTENT_TEMP_DIR)
    temp_sweep.sweep(folders, max_age_sec=temp_sweep.MAX_AGE_SEC + longest_job_sec)
