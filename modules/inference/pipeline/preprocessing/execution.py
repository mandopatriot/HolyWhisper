"""Execution-path helpers extracted from preprocessing.py to keep module size manageable."""

import logging

from modules.core import config, config_uvr, cpu_place, utils
from modules.inference.pipeline import mdx_batching, onnx_session_watch, openvino_resolver

from . import chunk_folder, provider
from .helpers import is_inside_any

logger = logging.getLogger(__name__)


def create_separator(lazy_import_separator, output_dir: str):
    """Create a Separator configured with project-default UVR settings."""
    chunk_folder.install()
    return lazy_import_separator()(
        output_dir=output_dir,
        model_file_dir=config.UVR_MODEL_DIR,
        output_format="WAV",
        # audio-separator's normalization_threshold is a *ceiling*: spec_utils.normalize
        # only attenuates when the stem peak exceeds it, and never amplifies (that is
        # amplification_threshold, which we leave unset). The old value of 0.01 therefore
        # pinned every vocal stem to 1% of full scale -- a 40 dB attenuation with no
        # upside. Whisper is fed 16-bit PCM, so that left roughly nine effective bits and
        # audibly quantized the speech: the fixture decoded "the quick brown fox dumps
        # over the lazy dog". 0.9 is the library default and still guards against clipping.
        normalization_threshold=0.9,
        output_single_stem="Vocals",
        # 0 is documented as "no chunking"; audio-separator wants None for that and rejects 0.
        chunk_duration=config.UVR_CHUNK_DURATION or None,
        mdx_params=config_uvr.mdx_params(),
        log_level=logging.INFO,
    )


def enable_separator_acceleration_flag(separator, target_providers, unit_name: str):
    """Enable audio-separator hardware acceleration when provider set is accelerated."""
    is_accelerated = any(
        provider
        in [
            "CUDAExecutionProvider",
            "OpenVINOExecutionProvider",
        ]
        for provider in target_providers
    )
    if is_accelerated:
        logger.debug("[System] Forcing hardware_acceleration_enabled for %s", unit_name)
        separator.hardware_acceleration_enabled = True


def try_openvino_candidate_load(separator, device_id: str, candidate: str, first_error: Exception) -> tuple[bool, Exception]:
    """Try loading UVR model on an alternate OpenVINO candidate device."""
    if openvino_resolver.is_openvino_family_disabled(candidate):
        logger.warning(
            "[UVR] Skipping OpenVINO retry candidate %s because family is disabled by runtime circuit-breaker",
            candidate,
        )
        return False, first_error

    # The first attempt's options, so no cache_dir: the retry can end on an Intel GPU, where loading
    # the cache back crashed the process (provider.py). No device list, the candidate is a device name.
    providers, options = provider.openvino_provider_config_for_preprocessing(candidate, "", [], config.PREPROCESS_THREADS)
    separator.onnx_execution_provider = providers
    openvino_resolver.set_openvino_context_options(options)

    try:
        logger.warning(
            "[UVR] OpenVINO init failed on %s (%s); retrying with alternate device %s",
            device_id,
            first_error,
            candidate,
        )
        separator.load_model(config.VOCAL_SEPARATION_MODEL)
        logger.info("[UVR] OpenVINO initialized on alternate device %s", candidate)
        return True, first_error
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as retry_error:
        if openvino_resolver.is_openvino_runtime_loader_error(retry_error):
            openvino_resolver.disable_all_openvino_families_for_runtime()
        return False, retry_error


def _from_this_run(path, effective_sep) -> bool:
    """True when the path is inside this run's separator output dir, the only stems a request may delete.

    A stem found by name in a fallback folder is used, but never tracked or deleted: it isn't
    known to be this run's output.
    """
    output_dir = getattr(effective_sep, "output_dir", None)
    return isinstance(output_dir, str) and isinstance(path, str) and is_inside_any(path, [output_dir])


def cleanup_extra_stems(resolve_stem_path_fn, extra_stems, effective_sep, audio_path, stem_path):
    """Delete this run's non-primary stems while preserving the selected vocal stem output."""
    for extra_stem in extra_stems:
        extra_path = resolve_stem_path_fn(extra_stem, effective_sep, audio_path)
        if _from_this_run(extra_path, effective_sep):
            utils.track_file(extra_path)
            if extra_path != stem_path:
                utils.secure_remove(extra_path)


def separate_audio(
    lock,
    sep,
    audio_path,
    *,
    use_cpu_lock,
    target_options,
    active_yield_cb,
    lazy_import_separator,
    separate_with_fallback,
):
    """Run separation with provider-context injection and ENOSPC fallback handling."""
    with lock:
        if target_options and "device_type" in target_options[0]:
            utils.THREAD_CONTEXT.ov_options = target_options[0]
        else:
            utils.THREAD_CONTEXT.ov_options = None

        def _make_separator(output_dir):
            """Build a fresh Separator pinned to a specific output directory."""
            new_sep = create_separator(lazy_import_separator, output_dir)
            new_sep.onnx_execution_provider = sep.onnx_execution_provider
            if getattr(sep, "hardware_acceleration_enabled", False):
                new_sep.hardware_acceleration_enabled = True
            seen_before = onnx_session_watch.sessions_seen()
            new_sep.load_model(config.VOCAL_SEPARATION_MODEL)
            mdx_batching.finish_load(getattr(new_sep, "model_instance", None), seen_before)
            return new_sep

        try:
            if use_cpu_lock:
                with cpu_place.cpu_lock_ctx():
                    return separate_with_fallback(sep, _make_separator, audio_path, yield_cb=active_yield_cb)
            return separate_with_fallback(sep, _make_separator, audio_path, yield_cb=active_yield_cb)
        finally:
            utils.THREAD_CONTEXT.ov_options = None


def resolve_isolation_output_path(resolve_stem_path_fn, stems, effective_sep, audio_path):
    """Resolve and clean isolation outputs, returning the selected stem path."""
    if not stems:
        return audio_path
    stem_path = resolve_stem_path_fn(stems[0], effective_sep, audio_path)
    if _from_this_run(stem_path, effective_sep):
        utils.track_file(stem_path)
    cleanup_extra_stems(resolve_stem_path_fn, stems[1:], effective_sep, audio_path, stem_path)
    return stem_path
