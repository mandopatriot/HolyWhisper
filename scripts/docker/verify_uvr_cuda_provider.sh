#!/bin/bash
# Fail the build when a CUDA preprocessing worker can't see the CUDA execution provider.
#
# The main process boots on the CPU runtime (/app/libs/cpu) and the UVR worker it spawns inherits that
# sys.path. If the worker imports onnxruntime before bootstrap switches it to /app/libs/nvidia, the CPU
# build's native library is loaded first, and the GPU build imported over it reports only the CPU
# providers: UVR then runs on the CPU on every NVIDIA host (RTX 5080 smoke, 2.0.0). No GPU is needed to
# see this, since the GPU build lists its providers without a device. The check starts the worker the
# way the app does and asks it which providers it has and which one it picks for an NVIDIA unit.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
# A file, not stdin: a spawned child re-imports the parent's main module by path.
cat >"$work/check.py" <<'PY'
import importlib
import multiprocessing
import os
import sys


def worker(result):
    from modules.inference.pipeline import preprocessing_worker

    unit = {"id": "cuda:0", "type": "CUDA", "name": "NVIDIA GPU 0"}
    env = {"ONEAPI_DEVICE_SELECTOR": "*:cpu", "HIP_VISIBLE_DEVICES": "", "ASR_PREPROCESS_DEVICE": "CUDA", "WHISPER_WORKER_CONTEXT": "1"}
    handle = preprocessing_worker._load(unit, env)
    manager = preprocessing_worker._MANAGERS[handle]
    ort = sys.modules["modules.inference.pipeline.preprocessing"].ort
    providers = list(ort.get_available_providers())
    chosen, _options = manager._resolve_providers(providers)
    result.update(file=ort.__file__, version=ort.__version__, providers=providers, chosen=list(chosen))


if __name__ == "__main__":
    # The main process boots first, as in the app. There's no GPU here, so it takes the CPU runtime.
    importlib.import_module("modules.core.config")

    os.environ["ASR_DEVICE"] = "CUDA"  # the worker serves an NVIDIA unit
    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager:
        result = manager.dict()
        process = context.Process(target=worker, args=(result,))
        process.start()
        process.join(300)  # a worker hung in a native import must fail the build, not stall it
        if process.is_alive():
            process.kill()
            sys.exit("the CUDA preprocessing worker did not finish within 300 s")
        found = dict(result)
    print(f"UVR worker: onnxruntime {found.get('version')} from {found.get('file')}, providers {found.get('providers')}, picks {found.get('chosen')}")
    if process.exitcode != 0 or "CUDAExecutionProvider" not in found.get("providers", []):
        sys.exit("the CUDA preprocessing worker's onnxruntime has no CUDAExecutionProvider")
    if not found.get("chosen") or found["chosen"][0] != "CUDAExecutionProvider":
        sys.exit(f"the CUDA preprocessing worker would run UVR on {found.get('chosen')}, not CUDAExecutionProvider")
PY
HOME="$work" TMPDIR="$work" WHISPER_PERSISTENT_DIR="$work/data" WHISPER_TEMP_DIR="$work/tmp" HF_HOME="$work/hf" PYTHONPATH=/app \
	PYTHONDONTWRITEBYTECODE=1 python3 "$work/check.py"
