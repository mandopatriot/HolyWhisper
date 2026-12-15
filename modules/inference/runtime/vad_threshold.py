"""The Silero threshold a request's speech detection uses: ``INTEL_VAD_THRESHOLD`` on INTEL-WHISPER.

``VAD_THRESHOLD`` drives the decode mask, the speech-region splitting, the decode of each gap
clip, the resume path and the after-decode speech check (finding the gaps uses
``LD_VAD_THRESHOLD``). On INTEL-WHISPER all of them use ``INTEL_VAD_THRESHOLD``
instead (0.3 by default, measured with compact mode on the Arc A380); every other engine keeps
``VAD_THRESHOLD`` (0.5), which has no measurement for a lower value. The engine is the one
serving the request's unit, so a CPU unit that fell back to faster-whisper keeps 0.5.

:func:`use_for` is called once the unit's model is known (``concurrency.model_lock_ctx``);
:func:`current` is what the readers call. Outside a request it is ``VAD_THRESHOLD``.
"""

from typing import Any

from modules.core import config, config_intel, engine_registry, utils


def for_engine(engine_type: str) -> float:
    """The threshold for requests served by ``engine_type``."""
    if engine_type == engine_registry.ENGINE_INTEL_WHISPER:
        return config_intel.INTEL_VAD_THRESHOLD
    return config.VAD_THRESHOLD


def use_for(model: Any) -> None:
    """Remember, for this request, the threshold of the engine that serves it."""
    utils.THREAD_CONTEXT.vad_threshold = for_engine(getattr(model, "engine_type", ""))


def current() -> float:
    """This request's threshold, or ``VAD_THRESHOLD`` when no engine has been chosen."""
    value = getattr(utils.THREAD_CONTEXT, "vad_threshold", None)
    return config.VAD_THRESHOLD if value is None else value
