#!/bin/bash
# The images leave out diffq: it's CC BY-NC 4.0 (non-commercial), and audio-separator needs it only
# for Demucs's quantized models. Fail the build if diffq is installed, or if audio-separator's
# MDX-Net path (the vocal isolation HolyWhisper runs) can't import without it.
set -euo pipefail
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import importlib
import importlib.util
import pathlib
import sys

if importlib.util.find_spec("diffq") is not None:
    sys.exit("diffq is installed; the images must not ship it (CC BY-NC 4.0)")
sys.path.insert(0, "/app/libs/cpu")  # onnxruntime, which the separator imports, lives here
sys.modules["diffq"] = None  # any import of it now fails, as it would at run time
importlib.import_module("audio_separator.separator")
importlib.import_module("audio_separator.separator.architectures.mdx_separator")

# An import check can't see a lazy "import diffq" inside a function that only runs during
# separation. So also read the package source. diffq may appear only in the Demucs code
# (uvr_lib_v5/demucs/ and the Demucs architecture), which the MDX path never loads.
package = pathlib.Path(importlib.util.find_spec("audio_separator").origin).parent
demucs_only = (package / "separator" / "uvr_lib_v5" / "demucs", package / "separator" / "architectures" / "demucs_separator.py")
outside = sorted(
    str(path.relative_to(package))
    for path in package.rglob("*.py")
    if "diffq" in path.read_text(encoding="utf-8", errors="replace")
    and not any(path == part or part in path.parents for part in demucs_only)
)
if outside:
    sys.exit("audio-separator mentions diffq outside its Demucs code, check it isn't on the MDX path: " + ", ".join(outside))
print("verify_mdx_without_diffq: the MDX path imports without diffq, and only the Demucs code mentions it")
PY
