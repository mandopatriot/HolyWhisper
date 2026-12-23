"""Translate on large-v3 when the unit runs large-v3-turbo: swap its engine for the request, then back.

Turbo was fine-tuned on transcription only; asked to translate, it returns the source language.
It is the default on the CPU and on INTEL-WHISPER, and Bazarr's whisper provider asks for
``task=translate`` when it wants English subtitles for audio in another language. So for a
translate request on a turbo unit, the unit's engine is unloaded, a large-v3 engine is built in
its place (its weights fetched once, pinned, into their own cache directory), the request runs
on it, and turbo is loaded back afterwards, whatever happened. The request holds its unit the whole
time; only a language detection it pauses for meets large-v3 there, and uses it.

The cost is two model loads around the decode, and large-v3's slower decode. It needs the room
for large-v3 alone, which is why turbo is unloaded first: on a 6 GB Arc A380 the two do not fit
together.

``TRANSLATE_WITH_LARGE_V3=false`` turns this off; translate requests on turbo then get the 400
from translation_guard.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
import threading
from typing import Any, Callable, Iterator, Optional

from modules.core import config, config_model_paths, engine_registry, model_provisioning, utils, whisper_family
from modules.inference.runtime import init_failures

logger = logging.getLogger(__name__)

#: What an engine build can raise; the same set model_manager.init_unit records as a load failure.
_LOAD_ERRORS = (ValueError, RuntimeError, ImportError, AttributeError, KeyError, OSError, TypeError)
#: One large-v3 download at a time: two units translating at once share its cache directory.
_PROVISION_LOCK = threading.Lock()
#: One swap build at a time, so two units translating at once never construct two large-v3 engines
#: together. Its own lock, not model_manager's pool lock, so a swap never waits for another unit's
#: load. Nothing else is acquired while it is held.
_BUILD_LOCK = threading.Lock()


def enabled() -> bool:
    """Whether translate requests on turbo swap to large-v3 (``TRANSLATE_WITH_LARGE_V3``, default on)."""
    return str(os.environ.get("TRANSLATE_WITH_LARGE_V3", "true")).strip().lower() not in ("false", "0", "no", "off")


def large_v3_for(engine: str) -> Optional[str]:
    """The large-v3 weights directory for ``engine``, or None for an engine this can't swap."""
    cache = str(getattr(config, "OV_CACHE_DIR", "") or "")
    if not cache:
        return None
    if engine == engine_registry.ENGINE_INTEL_WHISPER:
        return os.path.join(cache, config_model_paths.OV_LARGE_V3_SUBDIR)
    if engine == engine_registry.ENGINE_FASTER_WHISPER:
        return os.path.join(cache, config_model_paths.CT2_CACHE_SUBDIR)
    return None


def swappable(engine: str, model_id: str) -> bool:
    """Whether a translate request on this engine and weights would be served on large-v3."""
    return enabled() and whisper_family.is_turbo(model_id) and large_v3_for(engine) is not None


def _provision(engine: str, path: str) -> bool:
    """Fetch large-v3 for ``engine`` into ``path`` if it isn't there, one download at a time."""
    with _PROVISION_LOCK:
        if engine == engine_registry.ENGINE_INTEL_WHISPER:
            return bool(model_provisioning.ensure_openvino_whisper(path))
        return bool(model_provisioning.ensure_ct2_whisper(path, config_model_paths.DEFAULT_REPO))


def for_unit(model: Any, unit_id: str, task: str, build: Callable):
    """for_task for the hardware unit with this id, restoring turbo into model_manager's pool.

    Only the engine is rebuilt: the unit's preprocessor (vocal isolation, maybe loaded by this
    very request) stays as it is, where ``init_unit`` would replace it and strand the old one.
    The entry is dropped first, so a rebuild that fails leaves no unloaded engine behind; the
    next request then initialises the unit afresh, and the failure is recorded as a load failure.

    large-v3 is in the pool while it runs, for a language detection the request pauses for. With the unloaded
    turbo there, a detection after a worker restart loaded turbo under the unit's name, and the worker gave
    that to the rest of the translation.

    The builds don't take model_manager's pool lock: the request holds its unit for the whole task,
    and ``unload_models`` leaves the pool alone while a request is active.
    """
    manager = importlib.import_module("modules.inference.runtime.model_manager")
    unit = next((unit for unit in config.HARDWARE_UNITS if unit.get("id") == unit_id), {"id": unit_id})

    def _pooled(engine, path, swapped_unit):
        manager.MODEL_POOL[unit_id] = build(engine, path, swapped_unit)
        return manager.MODEL_POOL[unit_id]

    def _restore(restored_unit):
        manager.MODEL_POOL.pop(restored_unit.get("id"), None)
        engine = config.engine_for_unit(restored_unit)
        try:
            manager.MODEL_POOL[restored_unit.get("id")] = _built(build, engine, config.model_id_for_engine(engine), restored_unit)
        except _LOAD_ERRORS as exc:
            init_failures.record_init_failure(engine, restored_unit, exc)

    return for_task(model, unit, task, build=_pooled, restore=_restore)


def _swap_target(unit: dict, task: str) -> Optional[tuple[str, str]]:
    """``(engine, large-v3 path)`` when this task on this unit swaps, else None. The task first: it's free."""
    if str(task or "").strip().lower() != "translate":
        return None
    engine = config.engine_for_unit(unit)
    if not swappable(engine, config.model_id_for_engine(engine)):
        return None
    return engine, str(large_v3_for(engine))


@contextlib.contextmanager
def for_task(model: Any, unit: dict, task: str, *, build: Callable, restore: Callable) -> Iterator[Any]:
    """Yield the engine ``task`` should run on: ``model`` itself, or large-v3 swapped in for a translation.

    ``build(engine_type, model_id, unit)`` makes an engine; ``restore(unit)`` loads the unit's own
    engine back into the pool. Both come from model_manager, which owns the pool.
    """
    target = _swap_target(unit, task)
    if target is None:
        yield model
        return
    engine, path = target
    logger.info("[Translate] %s runs large-v3-turbo, which can't translate: swapping to large-v3 for this request.", unit.get("id"))
    if not _provision(engine, path):
        raise RuntimeError("large-v3, needed to translate, could not be downloaded")
    swapped = None
    threshold = getattr(utils.THREAD_CONTEXT, "vad_threshold", None)
    try:
        model.unload()
        swapped = _built(build, engine, path, unit)
        _use_large_v3_threshold(engine)
        yield swapped
    finally:
        utils.THREAD_CONTEXT.vad_threshold = threshold
        try:
            if swapped is not None:
                swapped.unload()
        finally:
            restore(unit)
            logger.info("[Translate] %s is back on large-v3-turbo.", unit.get("id"))


def _built(build: Callable, engine: str, path: str, unit: dict) -> Any:
    """``build(engine, path, unit)`` under _BUILD_LOCK, one swap build at a time."""
    with _BUILD_LOCK:
        return build(engine, path, unit)


def _use_large_v3_threshold(engine: str) -> None:
    """The speech threshold large-v3 runs with, for this request.

    The CPU turbo default lowers FASTER-WHISPER's threshold to 0.3 (vad_threshold); large-v3 keeps
    ``VAD_THRESHOLD`` (0.5). INTEL-WHISPER's own threshold applies to either model, so it stays.
    """
    if engine == engine_registry.ENGINE_FASTER_WHISPER:
        utils.THREAD_CONTEXT.vad_threshold = config.VAD_THRESHOLD
