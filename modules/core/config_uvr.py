"""Tuning settings for vocal separation (UVR / audio-separator MDX-Net).

Kept out of config.py, which is at its module-length limit. The defaults are what the
service always ran: audio-separator's MDX defaults and OpenVINO's own precision choice. They
exist so the cost of isolation can be measured and tuned on a device: on the Arc A380 the
default path isolated at about 0.2x the audio's duration, only about 1.6x faster than a
4-core CPU, which points at batching or precision.
"""

import os

from modules.core import config_paths

#: Spectrogram segments per model call. 1 is audio-separator's default; a GPU may run several
#: at once for little more than the cost of one.
UVR_MDX_BATCH_SIZE = int(config_paths.float_env("UVR_MDX_BATCH_SIZE", 1, minimum=1, maximum=16))
#: Overlap between neighbouring segments (audio-separator default 0.25). Less overlap means
#: fewer model calls (0.1: about 18% less time on a CPU) and more risk of seams.
UVR_MDX_OVERLAP = config_paths.float_env("UVR_MDX_OVERLAP", 0.25, minimum=0.05, maximum=0.75)
#: OpenVINO execution-provider precision for separation: FP16, FP32 or ACCURACY. Empty leaves
#: OpenVINO's default for the device.
_PRECISION = os.environ.get("UVR_OPENVINO_PRECISION", "").strip().upper()
UVR_OPENVINO_PRECISION = _PRECISION if _PRECISION in ("FP16", "FP32", "ACCURACY") else ""
#: Extra OpenVINO execution-provider options for separation, ``key=value`` pairs separated by
#: ``;`` (for example ``num_streams=2;reshape_input=input[1,4,3072,256]``). For measurement;
#: a value OpenVINO rejects makes the separator fall back as any provider error does.
UVR_OPENVINO_OPTIONS = {
    key.strip(): value.strip()
    for key, _, value in (item.partition("=") for item in os.environ.get("UVR_OPENVINO_OPTIONS", "").split(";"))
    if key.strip() and value.strip()
}


def mdx_params() -> dict:
    """audio-separator ``mdx_params`` with the tuned batch size and overlap."""
    return {"hop_length": 1024, "segment_size": 256, "overlap": UVR_MDX_OVERLAP, "batch_size": UVR_MDX_BATCH_SIZE, "enable_denoise": False}


def openvino_options() -> dict:
    """Extra OpenVINO provider options for separation (precision first, then the free-form ones)."""
    options = {"precision": UVR_OPENVINO_PRECISION} if UVR_OPENVINO_PRECISION else {}
    options.update(UVR_OPENVINO_OPTIONS)
    return options
