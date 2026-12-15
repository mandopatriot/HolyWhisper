"""The Silero threshold a request's speech detection uses: ``INTEL_VAD_THRESHOLD`` on INTEL-WHISPER.

``VAD_THRESHOLD`` drives the decode mask, the speech-region splitting, the decode of each gap
clip, the resume path and the after-decode speech check (finding the gaps uses
``LD_VAD_THRESHOLD``). On INTEL-WHISPER all of them use ``INTEL_VAD_THRESHOLD``
instead (0.3 by default, measured with compact mode on the Arc A380).

FASTER-WHISPER gets 0.3 too where it runs the CPU turbo default (``ASR_MODEL`` unset, the CPU;
``config_model_paths.cpu_turbo``) and ``VAD_THRESHOLD`` isn't set: on five CPU titles, turbo at
0.3 kept 2189 spoken lines of 2400 against large-v3 at 0.5's 2153, at WER 0.142 against 0.148
(docs/TUNING.md). Elsewhere it keeps ``VAD_THRESHOLD`` (0.5), which has no measurement for a
lower value. The engine is the one serving the request's unit.

:func:`use_for` is called once the unit's model is known (``concurrency.model_lock_ctx``);
:func:`current` is what the readers call. Outside a request it is ``VAD_THRESHOLD``.
"""

import os
from typing import Any

from modules.core import config, config_intel, config_model_paths, engine_registry, utils

#: FASTER-WHISPER's threshold under the CPU turbo default, unless VAD_THRESHOLD is set.
CPU_TURBO_THRESHOLD = 0.3


def for_engine(engine_type: str) -> float:
    """The threshold for requests served by ``engine_type``."""
    if engine_type == engine_registry.ENGINE_INTEL_WHISPER:
        return config_intel.INTEL_VAD_THRESHOLD
    if engine_type == engine_registry.ENGINE_FASTER_WHISPER and cpu_turbo_default():
        return CPU_TURBO_THRESHOLD
    return config.VAD_THRESHOLD


def cpu_turbo_default() -> bool:
    """Whether FASTER-WHISPER runs the CPU turbo default and VAD_THRESHOLD is left unset (empty counts as unset)."""
    if os.environ.get("VAD_THRESHOLD", "").strip():
        return False
    model_set = config_model_paths.model_is_set(os.environ)
    return config_model_paths.cpu_turbo(asr_model_set=model_set, asr_engine=config.ASR_ENGINE, device=config.DEVICE)


def use_for(model: Any) -> None:
    """Remember, for this request, the threshold of the engine that serves it."""
    utils.THREAD_CONTEXT.vad_threshold = for_engine(getattr(model, "engine_type", ""))


def current() -> float:
    """This request's threshold, or ``VAD_THRESHOLD`` when no engine has been chosen."""
    value = getattr(utils.THREAD_CONTEXT, "vad_threshold", None)
    return config.VAD_THRESHOLD if value is None else value
