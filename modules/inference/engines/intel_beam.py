"""Falling back to greedy decoding when OpenVINO GenAI cannot run beam search on a device.

``INTEL_GPU_BEAM_SEARCH`` lets a GPU keep ``ASR_BEAM_SIZE``. Where OpenVINO GenAI's Whisper
beam search does not work on that device, ``generate()`` raises on every request: on the
Arc A380 with openvino-genai 2026.3.1 (2026.5.1 works there) as

    Exception from runtime/iremote_tensor.hpp:32: Not Implemented          (word-timestamp pipeline)
    Logits batch size doesn't match the number of beams                      (plain pipeline)

Failing the request for a setting the operator turned on is the wrong trade, so on a GPU the
chunk is decoded again greedily, with the request's own repetition penalty, the engine is
marked beam-disabled, and every later chunk and request on it decodes greedily without
trying beam search again. The request then succeeds if the greedy decode does; an error
from the greedy retry, any other error, and any error on a CPU (where beam search works and
is the default) propagate unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

from modules.core import config_intel
from modules.inference.engines import intel_window_pad

logger = logging.getLogger(__name__)

#: Message fragments of the beam-search failures OpenVINO GenAI raises on a GPU.
BEAM_FAILURE_MARKERS = (
    "iremote_tensor.hpp",
    "Logits batch size doesn't match the number of beams",
)


def generate(engine: Any, audio: Any, gen_config: Any) -> Any:
    """``engine.pipeline.generate`` on audio padded to whole windows (intel_window_pad), the padding's output dropped."""
    window_audio, original_sec = intel_window_pad.padded(audio)
    result = _generate(engine, window_audio, gen_config)
    return result if window_audio is audio else intel_window_pad.trimmed(result, original_sec)


def _generate(engine: Any, audio: Any, gen_config: Any) -> Any:
    """``engine.pipeline.generate``, retried greedily once if beam search fails on the device."""
    try:
        return engine.pipeline.generate(audio, gen_config)
    except RuntimeError as error:
        if not _is_beam_failure(error, gen_config, engine.device):
            raise
        logger.warning(
            "[Intel] Beam search failed on %s (%s); decoding greedily from now on. Turn INTEL_GPU_BEAM_SEARCH off to skip the attempt.",
            engine.device,
            str(error).strip().splitlines()[-1],
        )
        engine.beam_disabled = True
        make_greedy(gen_config, getattr(engine, "greedy_penalty", config_intel.INTEL_REPETITION_PENALTY))
        return engine.pipeline.generate(audio, gen_config)


def make_greedy(gen_config: Any, penalty: float) -> None:
    """Switch a generation config to greedy decoding with the request's loop guard."""
    gen_config.num_beams = 1
    apply_loop_guard(gen_config, penalty)


def apply_loop_guard(gen_config: Any, penalty: float) -> None:
    """The loop guard for the config's decoding mode.

    Greedy gets ``repetition_penalty``. Beam search cannot: OpenVINO GenAI rejects any
    penalty but 1.0 with it. It gets ``no_repeat_ngram_size`` when
    ``INTEL_BEAM_NO_REPEAT_NGRAM_SIZE`` sets one; on the A380 (2026.5.1, Cars and Bubble
    Guppies) beam search without a guard wrote segments that repeat one phrase 200 times.
    """
    if gen_config.num_beams <= 1:
        gen_config.repetition_penalty = penalty
    elif config_intel.INTEL_BEAM_NO_REPEAT_NGRAM_SIZE:
        gen_config.no_repeat_ngram_size = config_intel.INTEL_BEAM_NO_REPEAT_NGRAM_SIZE


def _is_beam_failure(error: RuntimeError, gen_config: Any, device: str) -> bool:
    if getattr(gen_config, "num_beams", 1) <= 1 or not str(device or "").upper().startswith("GPU"):
        return False
    message = str(error)
    return any(marker in message for marker in BEAM_FAILURE_MARKERS)
