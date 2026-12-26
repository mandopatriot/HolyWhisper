"""Helper functions for audio preprocessing, chunk tracking, and ONNX Runtime patches."""

import errno
import importlib
import logging
import math
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

from modules.core import config, download_lock, model_integrity, utils
from modules.inference import scheduler
from modules.inference.pipeline import onnx_session_watch, openvino_resolver

from . import finished_pieces, onnx_errors
from .chunk_folder import raise_unless_out_dir_is_full, release_frames

logger = logging.getLogger(__name__)

CACHE_DIR = Path(config.PREPROCESSING_CACHE_DIR)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def candidate_output_dirs() -> list[str]:
    """Return ordered candidate output directories for UVR stem files."""
    candidates = [str(CACHE_DIR), config.PERSISTENT_TEMP_DIR, tempfile.gettempdir()]
    seen = set()
    result = []
    for d in candidates:
        if d not in seen:
            seen.add(d)
            result.append(d)
    return result


def _point_at(sep, out_dir: str) -> None:
    """Make the separator write to ``out_dir``. Its model got a copy of the folder when it was loaded, and writes there."""
    sep.output_dir = sep.model_instance.output_dir = out_dir


def separate_with_fallback(sep, audio_path, yield_cb=None, hooks=None):
    """Run UVR separation, retrying with the next directory when the finished vocals didn't fit in one.

    The caller holds the separator's lock, and gets it back pointed at the cache. So with the stems comes what
    holds the ``output_dir`` they are in.
    """
    hooks = hooks or {}
    candidate_dirs_fn = hooks.get("candidate_dirs_fn")
    disk_usage_fn = hooks.get("disk_usage_fn")

    folders = candidate_dirs_fn() if candidate_dirs_fn else candidate_output_dirs()
    candidates = _with_room(folders, audio_path)
    last_err = None
    try:
        for out_dir in candidates:
            stems, last_err = _try_separate_candidate(sep, audio_path, out_dir, yield_cb=yield_cb, disk_usage_fn=disk_usage_fn)
            if stems is not None:
                return stems, types.SimpleNamespace(output_dir=out_dir)
    finally:
        _point_at(sep, str(CACHE_DIR))

    # All candidates exhausted
    raise OSError(errno.ENOSPC, "No space left on any candidate output directory", ", ".join(folders)) from last_err


def _try_separate_candidate(sep, audio_path, out_dir, *, yield_cb=None, disk_usage_fn=None):
    try:
        os.makedirs(out_dir, exist_ok=True)
        _point_at(sep, out_dir)
        _initialize_chunk_tracking_context(sep, audio_path, yield_cb=yield_cb)
        _ensure_separator_permanent_patch(sep)
        return sep.separate(audio_path), None
    except (OSError, RuntimeError) as exc:
        raise_unless_out_dir_is_full(exc, out_dir)
        _log_no_space_fallback(out_dir, disk_usage_fn=disk_usage_fn)
        release_frames(exc)
        return None, exc


def _with_room(candidates, audio_path):
    size = os.path.getsize(audio_path) if os.path.isfile(audio_path) else 0
    room = config.resolve_temp_dir(str(CACHE_DIR), config.PERSISTENT_TEMP_DIR, config.TEMP_DIR_MIN_FREE_BYTES, size)
    return candidates if room == os.path.abspath(CACHE_DIR) else [d for d in candidates if d != str(CACHE_DIR)]


def _initialize_chunk_tracking_context(current_sep, audio_path, yield_cb=None):
    audio_dur = utils.get_audio_duration(audio_path)
    chunk_duration = getattr(current_sep, "chunk_duration", None)
    _reset_chunk_tracking_state(current_sep, yield_cb=yield_cb)
    if _is_valid_chunk_duration(audio_dur, chunk_duration):
        _set_chunk_tracking_state(current_sep, audio_dur, chunk_duration)


def _is_valid_chunk_duration(audio_dur: float, chunk_duration) -> bool:
    return (
        chunk_duration
        and isinstance(chunk_duration, (int, float))
        and not hasattr(chunk_duration, "_mock_self")
        and audio_dur > chunk_duration
    )


def progress_target():
    """Where separation progress goes: the scheduler, or the relay the isolated worker sets.

    In the isolated UVR worker the scheduler has no entry for the request's task (that lives in
    the API process), so every update was dropped with a "Missing task registry entry" warning.
    The worker sets ``uvr_progress_sink`` on its separation thread, and the parent applies the
    relayed updates to the request's task.
    """
    return getattr(utils.THREAD_CONTEXT, "uvr_progress_sink", None) or scheduler


def _reset_chunk_tracking_state(current_sep, yield_cb=None):
    utils.THREAD_CONTEXT.uvr_chunk_paths_len = 0
    utils.THREAD_CONTEXT.uvr_chunk_index = 0
    utils.THREAD_CONTEXT.uvr_audio_dur = 0.0
    utils.THREAD_CONTEXT.uvr_chunk_duration = 0
    utils.THREAD_CONTEXT.uvr_scheduler = progress_target()
    utils.THREAD_CONTEXT.uvr_yield_cb = yield_cb
    setattr(current_sep, "_chunk_paths_len", 0)
    setattr(current_sep, "_chunk_index", 0)
    setattr(current_sep, "_audio_dur", 0.0)


def _set_chunk_tracking_state(current_sep, audio_dur: float, chunk_duration: float):
    total_chunks = math.ceil(audio_dur / chunk_duration)
    utils.THREAD_CONTEXT.uvr_chunk_paths_len = total_chunks
    utils.THREAD_CONTEXT.uvr_chunk_index = 0
    utils.THREAD_CONTEXT.uvr_audio_dur = audio_dur
    utils.THREAD_CONTEXT.uvr_chunk_duration = chunk_duration
    setattr(current_sep, "_chunk_paths_len", total_chunks)
    setattr(current_sep, "_chunk_index", 0)
    setattr(current_sep, "_audio_dur", audio_dur)


def _ensure_separator_permanent_patch(current_sep):
    _ensure_orig_separate_file_attr(current_sep)
    if _separator_already_patched(current_sep):
        return
    patched = _build_permanent_patched_separate_file()
    setattr(current_sep, "_separate_file", types.MethodType(patched, current_sep))
    setattr(current_sep, "_is_permanently_patched", True)


def _ensure_orig_separate_file_attr(current_sep):
    if not hasattr(current_sep, "_orig_separate_file"):
        setattr(current_sep, "_orig_separate_file", finished_pieces.not_made_twice(getattr(current_sep, "_separate_file")))


def _separator_already_patched(current_sep) -> bool:
    return hasattr(current_sep, "_is_permanently_patched")


def _build_permanent_patched_separate_file():
    def permanent_patched_separate_file(self, audio_file_path, custom_output_names=None):
        if _should_delegate_outer_chunk_call():
            return _run_outer_chunk_delegate(self, audio_file_path, custom_output_names)
        _update_chunk_progress_start(self)
        _run_thread_yield_cb(self)
        res = getattr(self, "_orig_separate_file")(audio_file_path, custom_output_names)
        if not res:
            raise RuntimeError(f"UVR separation failed on {audio_file_path}: separator produced no output stems")
        _update_chunk_progress_end(self)
        _run_thread_yield_cb(self)
        return res

    return permanent_patched_separate_file


def _should_delegate_outer_chunk_call() -> bool:
    chunk_paths_len = getattr(utils.THREAD_CONTEXT, "uvr_chunk_paths_len", 0)
    is_outer = not getattr(utils.THREAD_CONTEXT, "uvr_in_chunk_processing", False)
    return is_outer and chunk_paths_len > 0


def _run_outer_chunk_delegate(sep, audio_file_path, custom_output_names=None):
    utils.THREAD_CONTEXT.uvr_in_chunk_processing = True
    try:
        with finished_pieces.of_film(sep, audio_file_path):
            return getattr(sep, "_orig_separate_file")(audio_file_path, custom_output_names)
    finally:
        utils.THREAD_CONTEXT.uvr_in_chunk_processing = False


def _update_chunk_progress_start(sep):
    _update_chunk_progress(sep, start_phase=True)


def _update_chunk_progress_end(sep):
    _update_chunk_progress(sep, start_phase=False)


def _update_chunk_progress(sep, start_phase: bool):
    context = _resolve_chunk_progress_context()
    if context is None:
        return

    chunk_paths_len, sched, chunk_idx = context
    audio_dur_val = getattr(utils.THREAD_CONTEXT, "uvr_audio_dur", 0.0)
    chunk_dur = getattr(utils.THREAD_CONTEXT, "uvr_chunk_duration", 0)
    processed_dur, pct = _compute_chunk_progress(start_phase, chunk_idx, chunk_paths_len, chunk_dur, audio_dur_val)
    if not start_phase:
        setattr(utils.THREAD_CONTEXT, "uvr_chunk_index", chunk_idx)
        setattr(sep, "_chunk_index", chunk_idx)

    sched.update_task_metadata(current_position=processed_dur)
    sched.update_task_progress(
        int(pct),
        f"Vocal Separation ({chunk_idx}/{chunk_paths_len} segments | "
        f"{utils.format_duration(processed_dur)} / {utils.format_duration(audio_dur_val)})",
    )


def _resolve_chunk_progress_context():
    chunk_paths_len = getattr(utils.THREAD_CONTEXT, "uvr_chunk_paths_len", 0)
    sched = getattr(utils.THREAD_CONTEXT, "uvr_scheduler", None)
    current_idx = getattr(utils.THREAD_CONTEXT, "uvr_chunk_index", 0)
    chunk_idx = current_idx + 1
    if not (chunk_paths_len > 0 and sched):
        return None
    if not (0 <= current_idx < chunk_paths_len and 1 <= chunk_idx <= chunk_paths_len):
        return None
    return chunk_paths_len, sched, chunk_idx


#: Isolation's part of the job's bar, 5-60%: it took 42-71% of the time of the jobs measured (Arc A380, RTX 5080, CPU).
_ISOLATION_FROM, _ISOLATION_SPAN = 5.0, 55.0


def _compute_chunk_progress(
    start_phase: bool,
    chunk_idx: int,
    chunk_paths_len: int,
    chunk_dur: float,
    audio_dur_val: float,
):
    done = chunk_idx - 1 if start_phase else chunk_idx
    return min(done * chunk_dur, audio_dur_val), _ISOLATION_FROM + done / chunk_paths_len * _ISOLATION_SPAN


def _run_thread_yield_cb(sep):
    """Let the job pause or end between two pieces.

    That lets go of the separator's lock, and another job can use it meanwhile. So it is pointed at the cache with its
    own piece length for that time: audio-separator sets both differently while it goes through the pieces.
    """
    current_yield_cb = getattr(utils.THREAD_CONTEXT, "uvr_yield_cb", None)
    if not current_yield_cb:
        return
    out_dir, chunk_duration = sep.output_dir, sep.chunk_duration
    _point_at(sep, str(CACHE_DIR))
    sep.chunk_duration = config.UVR_CHUNK_DURATION or None
    try:
        current_yield_cb()
    finally:
        _point_at(sep, out_dir)
        sep.chunk_duration = chunk_duration


def _log_no_space_fallback(out_dir: str, disk_usage_fn=None):
    disk_usage_fn = disk_usage_fn or shutil.disk_usage
    try:
        free_mb = disk_usage_fn(out_dir).free // (1024 * 1024)
    except OSError:
        free_mb = 0
    logger.warning(
        "[UVR] No space left on %s (%d MB free) — trying next fallback.",
        out_dir,
        free_mb,
    )


def stem_resolution_candidates(effective_sep, candidate_dirs_fn, source_audio_path=None):
    """Ordered directories a generated stem may be in: the run's output dir, then the fallback output dirs.

    Never the source file's own folder, even when it is one of the fallbacks (the system temp root,
    say). The source can be a client's file (a full-band WAV goes to separation unconverted), and a
    stem resolved next to it is tracked and deleted at request cleanup.
    """
    candidates = []
    run_output_dir = getattr(effective_sep, "output_dir", None)
    if run_output_dir:
        candidates.append(run_output_dir)
    source_dir = os.path.realpath(os.path.dirname(source_audio_path)) if source_audio_path else None
    candidates.extend(d for d in candidate_dirs_fn() if os.path.realpath(d) != source_dir)
    return candidates


def is_inside_any(path, dirs) -> bool:
    """True when the resolved path is one of the directories or inside one."""
    real = os.path.realpath(path)
    roots = [os.path.realpath(d) for d in dirs if d]
    return any(real == root or real.startswith(os.path.join(root, "")) for root in roots)


def existing_stem_candidates(path_value, base_dirs):
    """Yield existing absolute candidates for a relative stem path."""
    seen = set()
    for base_dir in base_dirs:
        if not base_dir or base_dir in seen:
            continue
        seen.add(base_dir)
        candidate = os.path.join(base_dir, path_value)
        if os.path.exists(candidate):
            yield candidate


def run_optional_yield(yield_cb):
    """Invoke cooperative yield callback when supplied."""
    if yield_cb:
        yield_cb()


def log_isolation_complete(unit_name: str, p_start: float, audio_dur: float, provider: str | None = None):
    """Emit standardized UVR completion log with speed metrics.

    The provider is named because ``unit_name`` is the unit the task was holding, not the
    device that did the work. Those differ exactly when something has fallen back, so the
    line read "Isolation complete on NVIDIA GPU 0" on a run whose /status correctly recorded
    ``uvr_execution: {device: CPU, fallback: true}`` -- the log being the more visible of the
    two, and the one quoted in reports. Measured on the RTX 5090 host, 2026-09-08.
    """
    dur = time.time() - p_start
    speed_val = audio_dur / dur if dur > 0 else 0.0
    logger.info(
        "[UVR] Isolation complete on %s [ONNX: %s] (Duration: %s | Audio: %s | Speed: %.2fx)",
        unit_name,
        provider or "unreported",
        utils.format_duration(dur),
        utils.format_duration(audio_dur),
        speed_val,
    )


def apply_onnx_optimizations(module_obj=None):
    """
    Monkeypatch ONNX Runtime and audio-separator for hardware acceleration.
    """
    try:
        curr_ort = _ensure_onnxruntime_loaded(module_obj)
        _patch_onnx_inference_session(curr_ort)
        _patch_audio_separator_onnx_check()
    except (
        ImportError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
    ) as patch_err:
        logger.warning("[System] Failed to apply ONNX optimizations: %s", patch_err)


def _ensure_onnxruntime_loaded(module_obj=None):
    if module_obj is None:
        module_obj = sys.modules[__name__]
    if getattr(module_obj, "ort", None) is None:
        setattr(module_obj, "ort", importlib.import_module("onnxruntime"))
    rebind_replaced_onnxruntime(module_obj)
    return getattr(module_obj, "ort")


def rebind_replaced_onnxruntime(module_obj) -> None:
    """Point ``module_obj.ort`` at the onnxruntime loaded now, when an import replaced it.

    The spawned UVR worker inherits the parent's sys.path, so ``import onnxruntime`` at the
    top of the preprocessing package succeeds, and then bootstrap (imported through config)
    evicts it and imports it again. Patching the evicted module's InferenceSession missed
    every session audio-separator built, and the OpenVINO EP ran on its default, the CPU.
    """
    bound = getattr(module_obj, "ort", None)
    live = sys.modules.get("onnxruntime")
    if not isinstance(bound, types.ModuleType) or live is None or live is bound:
        return
    logger.info("[System] ONNX Runtime was imported again after this module bound it; using the one loaded now")
    setattr(module_obj, "ort", live)


def _patch_onnx_inference_session(curr_ort):
    if getattr(curr_ort.InferenceSession, "is_patched", False) is True:
        return
    logger.debug("Optimization: Deep-patching ONNX InferenceSession...")
    original_init = curr_ort.InferenceSession.__init__

    def patched_init(
        self,
        model_path,
        sess_options=None,
        providers=None,
        provider_options=None,
        **kwargs,
    ):
        ctx_options = getattr(utils.THREAD_CONTEXT, "ov_options", None)
        providers = openvino_resolver.force_openvino_provider_if_needed(providers, ctx_options)
        session_options = openvino_resolver.session_openvino_options(providers, provider_options, ctx_options)
        provider_options = openvino_resolver.merge_openvino_provider_options(providers, provider_options, session_options)
        result = original_init(self, model_path, sess_options, providers, provider_options, **kwargs)
        onnx_session_watch.note_session_seen()
        # Only an explicit request in this context may mark a device family unavailable.
        reported = openvino_resolver.log_openvino_cpu_fallback(self, ctx_options)
        openvino_resolver.report_session_device(self, providers, provider_options, session_options, fallback_reported=reported)
        return result

    curr_ort.InferenceSession.__init__ = patched_init
    curr_ort.InferenceSession.is_patched = True


_DEFAULT_UVR_HASH_METADATA = {
    "compensate": 1.01,
    "mdx_dim_f_set": 3072,
    "mdx_dim_t_set": 8,
    "mdx_n_fft_scale_set": 6144,
    "primary_stem": "Instrumental",
}


def _invoke_original_hash_loader(orig_load_hash, *args, **kwargs):
    if not orig_load_hash:
        return None, None
    try:
        loaded = orig_load_hash(*args, **kwargs)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return None, exc
    return loaded or None, None


def _is_default_uvr_hash_model(*args, **kwargs) -> bool:
    haystack = " ".join(str(part) for part in args) + " " + " ".join(str(val) for val in kwargs.values())
    return "UVR-MDX-NET-Inst_HQ_3" in haystack


def _safe_load_model_data_using_hash(orig_load_hash, *args, **kwargs):
    loaded, load_error = _invoke_original_hash_loader(orig_load_hash, *args, **kwargs)
    if loaded:
        return loaded
    if orig_load_hash is None or _is_default_uvr_hash_model(*args, **kwargs):
        return dict(_DEFAULT_UVR_HASH_METADATA)
    if load_error is not None:
        raise load_error
    return None


#: The one isolation model whose checksum is known.
_VERIFIED_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"


def _verified_local_uvr_model(model_filename, model_path):
    """The audio-separator model tuple for a verified local HQ_3 file, else None.

    One that fails verification may still be on its way, in another container.
    """
    if not (os.path.exists(model_path) and model_filename == _VERIFIED_MODEL):
        return None
    # The digest model_provisioning._validate_uvr checks too. By its size alone, a file cut off and padded passed.
    if model_integrity.verify_onnx_model_file(model_path, min_bytes=10 * 1024 * 1024, expected_sha256=model_integrity.UVR_MDX_HQ3_SHA256):
        return (model_filename, "MDX", "UVR-MDX-NET-Inst_HQ_3", model_path, None)
    logger.warning(
        "[UVR] Local model file %s failed integrity check.",
        model_path,
    )
    return None


_UNLISTED_MODEL_ERROR = "not found in supported model files"


def _is_plain_onnx_name(model_filename) -> bool:
    """A bare .onnx filename: no directory part, so it can only name a file in the model folder."""
    name = str(model_filename)
    return name.endswith(".onnx") and name == os.path.basename(name) and name not in (".", "..") and "\\" not in name


def _unlisted_local_mdx_model(model_filename, model_path):
    """The model tuple for a local .onnx that audio-separator doesn't list, else None.

    Lets VOCAL_SEPARATION_MODEL name a file placed in the model folder, such as an INT8
    copy of HQ_3. It loads as an MDX model; its parameters come from the hash lookup, which
    falls back to HQ_3's for a name containing UVR-MDX-NET-Inst_HQ_3.
    """
    if not _is_plain_onnx_name(model_filename) or not os.path.isfile(model_path):
        return None
    logger.warning(
        "[UVR] %s is not in audio-separator's model list; loading the local file as an MDX model (no checksum to verify it against)",
        model_path,
    )
    return (model_filename, "MDX", os.path.splitext(model_filename)[0], model_path, None)


def _download_or_local(self, orig_download, model_filename, model_path):
    """audio-separator's download, or the local file when the library doesn't list the name."""
    if not orig_download:
        return _unlisted_local_mdx_model(model_filename, model_path)
    try:
        return orig_download(self, model_filename)
    except ValueError as exc:
        local_model = _unlisted_local_mdx_model(model_filename, model_path) if _UNLISTED_MODEL_ERROR in str(exc) else None
        if local_model is None:
            raise
        return local_model


def _fetched_model(self, orig_download, model_filename, model_path):
    """The model tuple: what another container has downloaded meanwhile, else a new download."""
    local_model = _verified_local_uvr_model(model_filename, model_path)
    if local_model is None:
        if model_filename == _VERIFIED_MODEL:
            model_integrity.purge_corrupted_path(model_path, description="UVR model file")
        local_model = _download_or_local(self, orig_download, model_filename, model_path)
    if local_model is None:
        raise FileNotFoundError(f"Model file {model_filename} not found at {model_path}")
    return local_model


def _make_safe_download_model_files(orig_download):
    def safe_download_model_files(self, model_filename):
        model_path = os.path.join(self.model_file_dir, f"{model_filename}")
        local_model = _verified_local_uvr_model(model_filename, model_path)
        if local_model is not None:
            return local_model
        if model_filename != _VERIFIED_MODEL and os.path.exists(model_path):  # taken as it is, so there's no download to wait for
            return _fetched_model(self, orig_download, model_filename, model_path)
        with download_lock.held(model_path):  # another container's download looks like a broken file until it's through
            return _fetched_model(self, orig_download, model_filename, model_path)

    return safe_download_model_files


def _make_safe_load_model_data_using_hash(orig_load_hash):
    def safe_load_model_data_using_hash(*args, **kwargs):
        return _safe_load_model_data_using_hash(orig_load_hash, *args, **kwargs)

    return safe_load_model_data_using_hash


def _make_safe_separate(orig_separate):
    def safe_separate(self, audio_file_path, custom_output_names=None):
        if orig_separate:
            out = orig_separate(self, audio_file_path, custom_output_names)
            if not out:
                raise RuntimeError(f"audio-separator failed to process file {audio_file_path} (returned empty stems)")
            return out
        raise RuntimeError("audio-separator separate() original implementation is missing; cannot perform vocal separation")

    return safe_separate


def _patch_separator_class(separator_cls) -> None:
    logger.debug("Optimization: Patching Separator class detection logic...")
    separator_cls.check_onnxruntime = lambda self: None

    # Offline fallback for download_model_files and model parameters to prevent GitHub 429.
    # Every original is read before any is replaced.
    orig_download = getattr(separator_cls, "download_model_files", None)
    orig_load_hash = getattr(separator_cls, "load_model_data_using_hash", None)
    orig_separate = getattr(separator_cls, "separate", None)

    separator_cls.download_model_files = _make_safe_download_model_files(orig_download)
    separator_cls.load_model_data_using_hash = _make_safe_load_model_data_using_hash(orig_load_hash)
    separator_cls.separate = _make_safe_separate(orig_separate)
    onnx_errors.rename_in(separator_cls)
    separator_cls.is_patched = True


def _patch_audio_separator_onnx_check():
    try:
        audio_separator = importlib.import_module("audio_separator.separator")
        separator_cls = audio_separator.Separator
        if getattr(separator_cls, "is_patched", False) is not True:
            _patch_separator_class(separator_cls)
    except ImportError:
        pass


def _ensure_provider_option_entry_dict(provider_options, index: int):
    """Ensure provider_options[index] is a dictionary and return normalized list."""
    while len(provider_options) <= index:
        provider_options.append({})
    if not isinstance(provider_options[index], dict):
        provider_options[index] = {}
    return provider_options


def _log_openvino_cpu_fallback(session, ctx_options) -> None:
    """Backward-compatible alias used by tests for OpenVINO CPU fallback logging."""
    openvino_resolver.log_openvino_cpu_fallback(session, ctx_options)


def set_openvino_context_options(target_options) -> None:
    """Set OpenVINO options in thread context."""
    openvino_resolver.set_openvino_context_options(target_options)
