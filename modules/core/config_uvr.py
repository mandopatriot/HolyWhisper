"""Tuning settings for vocal separation (UVR / audio-separator MDX-Net).

Kept out of config.py, which is at its module-length limit. The baseline is audio-separator's
MDX defaults (batch 1, overlap 0.25) and OpenVINO's own precision choice. The service
default differs in one place: overlap 0.1, which was faster on an Arc A380 with accuracy
equal or better on three test titles (one TV episode, one cartoon, one film). The settings
exist so the cost of isolation can be measured and tuned on a device. A value that is not
used is logged, so a benchmark run shows which settings took effect.
"""

import logging
import os

from modules.core import config_paths

logger = logging.getLogger(__name__)

_PRECISIONS = ("FP16", "FP32", "ACCURACY")
#: Provider options the free-form setting may not set: the device is resolved per unit, an
#: on-disk kernel cache is deliberately not used for separation (provider.py), and precision
#: has its own checked setting.
_RESERVED_OPTIONS = ("device_type", "cache_dir", "precision")


def _precision() -> str:
    raw = os.environ.get("UVR_OPENVINO_PRECISION", "").strip().upper()
    if raw and raw not in _PRECISIONS:
        logger.warning("[Config] UVR_OPENVINO_PRECISION=%r is not one of %s; using the device default.", raw, ", ".join(_PRECISIONS))
        return ""
    return raw


def _options() -> dict:
    options = {}
    for item in filter(str.strip, os.environ.get("UVR_OPENVINO_OPTIONS", "").split(";")):
        pair = _option(item)
        if pair:
            options[pair[0]] = pair[1]
    return options


def _option(item: str) -> tuple | None:
    key, _, value = (part.strip() for part in item.partition("="))
    if key and value and key not in _RESERVED_OPTIONS:
        return key, value
    reserved = ", ".join(_RESERVED_OPTIONS)
    logger.warning("[Config] UVR_OPENVINO_OPTIONS entry %r ignored (needs key=value; %s are not allowed).", item.strip(), reserved)
    return None


#: Overlapping windows per separation model call. audio-separator 0.48.0 never batches
#: (its demix sends one window per call), so above 1 our own demix loop stacks this many
#: (modules/inference/pipeline/mdx_batching.py). 1 keeps the library's loop, and so do
#: models without MDX's demix/run_model, ONNX models with a fixed batch axis, and the
#: match-mix demix pass (its own chunk size).
UVR_MDX_BATCH_SIZE = config_paths.int_env("UVR_MDX_BATCH_SIZE", 1, minimum=1, maximum=16)
#: On a graphics card or an NPU, the processor transforms the next window and the last one back while the card works on this
#: one (mdx_batching). The voice is the same. Off by default: it saves time on an Arc A380, not on an RTX 5080, and nobody has
#: measured a weak processor.
UVR_PREPARE_AHEAD = config_paths.bool_env("UVR_PREPARE_AHEAD", False)
#: Overlap between neighbouring segments. 0.1, against audio-separator's 0.25: on an Arc A380
#: it cut isolation of a 10-minute clip from 47.9 s to 40.5 s, with whole-file accuracy equal or
#: better on the three test titles. Raise it if seams are heard.
UVR_MDX_OVERLAP = config_paths.float_env("UVR_MDX_OVERLAP", 0.1, minimum=0.05, maximum=0.75)
#: OpenVINO execution-provider precision for separation: FP16, FP32 or ACCURACY. Empty leaves
#: OpenVINO's default for the device.
UVR_OPENVINO_PRECISION = _precision()
#: Extra OpenVINO execution-provider options for separation, ``key=value`` pairs separated by
#: ``;`` (for example ``num_streams=2``), for measurement. ``device_type``, ``cache_dir`` and
#: ``precision`` are refused.
UVR_OPENVINO_OPTIONS = _options()
#: Isolate from the request's original media (44.1 kHz stereo) when it has some, such as a
#: container upload or a mapped local_path or video_file, instead of the 16 kHz mono WAV the decoder gets.
#: Off by default: on six titles it kept more of every voice, which helped where the
#: subtitles include songs (a cartoon) but added background lyrics and non-dialogue speech
#: elsewhere, with dialogue accuracy about equal. To be re-judged once sung and
#: non-English lines are filtered. Raw-PCM uploads have no full band and keep the 16 kHz path.
UVR_FULL_BAND = os.environ.get("UVR_FULL_BAND", "false").strip().lower() in ("1", "true", "yes", "on")

#: Keep the finished pieces of a film's isolation, so that a language detection in between costs none of them
#: (preprocessing/finished_pieces.py). Off by default: tried on a processor, not yet on a card.
UVR_KEEP_PIECES = config_paths.bool_env("UVR_KEEP_PIECES", False)


def mdx_params() -> dict:
    """audio-separator ``mdx_params`` with the tuned batch size and overlap."""
    return {"hop_length": 1024, "segment_size": 256, "overlap": UVR_MDX_OVERLAP, "batch_size": UVR_MDX_BATCH_SIZE, "enable_denoise": False}


def openvino_options() -> dict:
    """Extra OpenVINO provider options for separation (precision, then the free-form ones)."""
    options = {"precision": UVR_OPENVINO_PRECISION} if UVR_OPENVINO_PRECISION else {}
    options.update(UVR_OPENVINO_OPTIONS)
    return options


def with_openvino_options(options: dict) -> dict:
    """``options`` (a resolved provider config) with the tuning applied, its device kept."""
    return {**options, **openvino_options(), "device_type": options.get("device_type")}


#: Selective isolation (``modules/inference/pipeline/selective_isolation.py``): isolate only the
#: stretches where the sound tagger hears music at or above this probability, and decode the rest
#: from the mix. 0 (the default) isolates the whole file as before. A request's
#: ``selective_isolation`` overrides it. On nine titles (window 9, a splice of runs with and
#: without isolation, 2026-12-17), 0.5 isolated 41% of the audio and kept about 80% of full
#: isolation's WER gain and 70% of its extra lines; measured end to end, not yet.
SELECTIVE_ISOLATION_MUSIC = config_paths.float_env("SELECTIVE_ISOLATION_MUSIC", 0.0, minimum=0.0, maximum=1.0)
