#!/bin/bash
# The images leave out diffq: it's CC BY-NC 4.0 (non-commercial), and audio-separator needs it only
# for Demucs's quantized models. Fail the build if diffq is installed, or if audio-separator's
# MDX-Net path (the vocal isolation HolyWhisper runs) can't import without it.
set -euo pipefail
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import importlib
import importlib.util
import sys

if importlib.util.find_spec("diffq") is not None:
    sys.exit("diffq is installed; the images must not ship it (CC BY-NC 4.0)")
sys.path.insert(0, "/app/libs/cpu")  # onnxruntime, which the separator imports, lives here
sys.modules["diffq"] = None  # any import of it now fails, as it would at run time
importlib.import_module("audio_separator.separator")
importlib.import_module("audio_separator.separator.architectures.mdx_separator")
print("verify_mdx_without_diffq: the MDX path imports without diffq")
PY
