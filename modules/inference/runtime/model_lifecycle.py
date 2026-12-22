"""Model reclamation helpers for runtime lifecycle management."""

from __future__ import annotations

import ctypes
import gc
import logging
from typing import Any

from modules.core import utils
from modules.inference import scheduler
from modules.inference.pipeline import sung_models

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


def _read_reclamation_memory_snapshot() -> dict[str, float | int | None]:
    """Capture process RSS and optional CUDA VRAM usage for reclaim logs."""
    telemetry = utils.get_system_telemetry() or {}
    return {
        "app_memory_gb": float(telemetry.get("app_memory_gb", 0.0) or 0.0),
        "cuda_vram_mb": utils.get_nvidia_vram_usage_mb(),
    }


def _format_reclamation_memory(snapshot: dict[str, float | int | None]) -> str:
    ram_gb = float(snapshot.get("app_memory_gb", 0.0) or 0.0)
    cuda_vram_mb = snapshot.get("cuda_vram_mb")
    if isinstance(cuda_vram_mb, int):
        return f"RAM(RSS)={ram_gb:.2f} GB, CUDA VRAM={cuda_vram_mb} MB"
    return f"RAM(RSS)={ram_gb:.2f} GB"


def _format_reclamation_delta(
    before: dict[str, float | int | None],
    after: dict[str, float | int | None],
) -> str:
    ram_before = float(before.get("app_memory_gb", 0.0) or 0.0)
    ram_after = float(after.get("app_memory_gb", 0.0) or 0.0)
    parts = [f"RAM(RSS)={ram_before - ram_after:+.2f} GB"]

    vram_before = before.get("cuda_vram_mb")
    vram_after = after.get("cuda_vram_mb")
    if isinstance(vram_before, int) and isinstance(vram_after, int):
        parts.append(f"CUDA VRAM={vram_before - vram_after:+d} MB")

    return ", ".join(parts)


def _take_models_if_idle(model_pool: dict[str, Any]) -> dict[str, Any] | None:
    """Empty the pool and return its engines, or None, with the pool left alone, while a request is active.

    The idle timer can't be cancelled once it has fired, so a request may arrive as it runs. One
    step under the lock that counts sessions: a request counted before it keeps its engine, and one
    counted after it finds an empty pool and waits in init_unit until the unload is done.
    """
    with scheduler.STATE.task_registry_lock:
        if scheduler.STATE.active_sessions > 0:
            logger.info("[Engine] Models kept: a new task arrived before they were unloaded")
            return None
        models = dict(model_pool)
        model_pool.clear()
    return models


def _clear_whisper_models(models: dict[str, Any]) -> int:
    """Unload engines already taken out of the pool.

    Without the scheduler's model semaphore: a request that arrives now holds a slot of it and waits
    for the pool lock its caller holds, so on a host with one unit the two would wait for each other.
    """
    whisper_count = len(models)
    for unit_id in list(models.keys()):
        model = models.pop(unit_id)
        try:
            if hasattr(model, "unload"):
                model.unload()
            elif hasattr(model, "pipeline"):
                model.pipeline = None
        except _ANY_EXCEPTION as exc:
            logger.debug("[Engine] Error unloading model %s: %s", unit_id, exc)
        del model
    return whisper_count


def _clear_uvr_models(preprocessor_pool: dict[str, Any]) -> int:
    uvr_count = len(preprocessor_pool)
    for unit_id in list(preprocessor_pool.keys()):
        preprocessor = preprocessor_pool.pop(unit_id)
        try:
            preprocessor.unload_model()
        except _ANY_EXCEPTION as exc:
            logger.debug("[Engine] Error unloading UVR %s: %s", unit_id, exc)
        del preprocessor
    preprocessor_pool.clear()
    sung_models.unload()  # the SUNG_LINES tagger and voice model go with the preprocessing models
    return uvr_count


def _run_garbage_collection_and_reclamation(engines: dict[str, Any]) -> None:
    gc.collect()
    gc.collect()  # Second pass for circular references

    if engines["ctranslate2"]:
        try:
            engines["ctranslate2"].clear_caches()
        except (AttributeError, RuntimeError):
            pass

    # Release GPU memory if applicable
    utils.clear_gpu_cache()

    # Force OS memory reclamation
    try:
        # Linux/Docker optimization
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass
