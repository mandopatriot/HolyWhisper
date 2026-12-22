# Each image starts from one of HolyWhisper's prebuilt base images (docker/base.Dockerfile,
# docs/BASE_IMAGES.md): the flattened runtime base with its Ubuntu packages from a snapshot.ubuntu.com
# date, /opt/venv and, per flavour, the CUDA and Intel runtimes; and FFmpeg. They're rebuilt weekly,
# so a normal build fetches no Ubuntu packages except the wheel toolchain each deps stage installs
# and purges. Dependabot moves these digests when a weekly build moves its -latest tag.
# OS_BASE picks the flavour per target: os-ubuntu (cpu), os-ubuntu-cuda (nvidia, nvidia-whisperx),
# os-openvino (intel, intel-xpu), os-openvino-cuda (nvidia-intel, full).
ARG OS_BASE=os-openvino

FROM ghcr.io/mandopatriot/holywhisper-base:ubuntu-latest@sha256:31ec60d8a471eb07bcbfdce568f41c71c021b46dac206d36f6768f79a6a8d92a AS os-ubuntu
FROM ghcr.io/mandopatriot/holywhisper-base:ubuntu-cuda-latest@sha256:d523b9e01d6bff000eae70dcf6386fb63a7a2f737d1b1f7200a16b1f350e8fcd AS os-ubuntu-cuda
FROM ghcr.io/mandopatriot/holywhisper-base:openvino-2026.5.1-latest@sha256:9d7e57a18fdbb20035511bf62d9a9293be96950e11e5ab04ea65cc7022bfdeb1 AS os-openvino
FROM ghcr.io/mandopatriot/holywhisper-base:openvino-2026.5.1-cuda-latest@sha256:8be8da37058fdd13701cae2a00ee7567afcade7b280a76d9b75e01d0e619fb4d AS os-openvino-cuda
FROM ghcr.io/mandopatriot/holywhisper-base:ffmpeg-9.0.3-latest@sha256:5f5e47efd8ad1049dc0adeffbec87ebdf80165e1fb3542f178a4937a5ef146b8 AS ffmpeg-bin

# Stage 0: Swagger UI Assets
FROM swaggerapi/swagger-ui:v5.36.0@sha256:a6c9dae9b7bf7aa691ad8cf76574d0a9c3c8ce6e0d3946d6bb55acc36f24c4e5 AS swagger-ui-source

# Stage 2: Shared application base, on the flavour OS_BASE picks.
FROM ${OS_BASE} AS base
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
USER root
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

ARG POETRY_VERSION=2.5.1
# Keep in sync with PIP_VERSION in scripts/ci/dependencies.env
ARG PIP_VERSION=26.3
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV PIP_DEFAULT_TIMEOUT=300
ENV INTEL_OPENVINO_DIR=/opt/intel/openvino

# LD_LIBRARY_PATH, PATH, VIRTUAL_ENV and the OpenVINO variables come from the base image: the system
# OpenCL loader first, and on the CUDA flavours both CUDA majors' library directories after it.

# FFmpeg, prebuilt from its signed release tarball (the ffmpeg base image holds /usr/local only)
COPY --from=ffmpeg-bin /usr/local/ /usr/local/
RUN ldconfig && ffmpeg -version && ffprobe -version

# The shared runtime tools (wget, gnupg, patchelf, ca-certificates, python3, python3-venv) and
# /opt/venv are in the base image. build-essential and python3-dev stay out: each deps stage
# installs and purges them within one RUN, so their bytes never reach a layer.

WORKDIR /app
COPY pyproject.toml poetry.lock* ./
COPY scripts/docker/ /usr/local/build/
# The entrypoint (scripts/docker/entrypoint.sh): starts as root only to hand the app folders to
# PUID:PGID and add the GPU groups, then drops to that identity (65534, nobody, by default) with
# setpriv before Python starts. A container started with `user:` skips it.
COPY --chmod=0755 scripts/docker/entrypoint.sh /usr/local/bin/holywhisper-entrypoint
RUN /usr/bin/setpriv --version

RUN --mount=type=cache,target=/root/.cache \
  python3 -m pip install --no-cache-dir --upgrade "pip==${PIP_VERSION}"

ENV POETRY_HTTP_TIMEOUT=1800
ENV PIP_DEFAULT_TIMEOUT=1800
ENV POETRY_VIRTUALENVS_CREATE=false

ENV HF_HOME=/app/model_cache/huggingface
# No usage reports from libraries: huggingface_hub's telemetry pings, and pyannote.audio's usage
# metrics (on by default, sent to otel.pyannote.ai; the nvidia-whisperx and full images ship it).
ENV HF_HUB_DISABLE_TELEMETRY=1 PYANNOTE_METRICS_ENABLED=0

# Application code
COPY modules/ ./modules/
COPY scripts/ ./scripts/
COPY static/ ./static/
COPY --from=swagger-ui-source /usr/share/nginx/html/swagger-ui.css ./static/swagger-ui.css
COPY --from=swagger-ui-source /usr/share/nginx/html/swagger-ui-bundle.js ./static/swagger-ui-bundle.js
COPY --from=swagger-ui-source /usr/share/nginx/html/favicon-32x32.png ./static/favicon.png
COPY holywhisper.py .

# Models are NOT baked into the image. They are provisioned at startup into the
# persistent /app/model_cache volume by modules/core/model_provisioning.py; tasks
# submitted before the download finishes wait in the scheduler queue.

# /app/model_cache is created here, not only by compose's init-permissions service. The
# plain `docker run` invocations in docs/SETUP.md have no init container, and HF_HOME points
# inside this directory -- so without it provisioning tried to create a directory under
# root-owned /app as the `nobody` runtime user and failed on first start.
RUN mkdir -p /app/data && chmod 777 /app/data && \
  mkdir -p /app/model_cache && chmod 777 /app/model_cache && \
  mkdir -p /app/.cache && chmod -R 777 /app/.cache && \
  mkdir -p /tmp/whisper && chmod 777 /tmp/whisper && \
  mkdir -p /tmp/numba-cache && chmod 777 /tmp/numba-cache

ENV WHISPER_TEMP_DIR=/tmp/whisper
ENV WHISPER_PERSISTENT_DIR=/app/data
ENV NUMBA_CACHE_DIR=/tmp/numba-cache

# Stage 3: Python dependencies.
#
# Two variants, because torch from PyPI bundles ~3.3GB of CUDA libraries
# (site-packages/nvidia + triton) that are dead weight without an NVIDIA GPU. The CPU
# wheel must be installed in the SAME layer as the rest of the dependency tree -- swapping
# it in a later layer would leave the CUDA files in the earlier layer and save nothing.
#
# torch itself cannot be dropped: audio-separator requires it, and vocal separation is on by
# default in the GPU images.
USER nobody

FROM base AS deps-cuda
USER root
# The wheel toolchain is installed and purged within THIS single RUN (the purge is inside
# strip_build_artifacts.sh at the end), so the package bytes never reach a committed layer.
RUN --mount=type=cache,target=/root/.cache \
  --mount=type=cache,target=/var/cache/apt,sharing=locked \
  --mount=type=cache,target=/var/lib/apt,sharing=locked \
  apt-get update && \
  # The packages before the toolchain: strip_build_artifacts.sh purges exactly what was added
  # since, instead of trusting apt's auto-installed marks, which live in the shared
  # /var/lib/apt cache mount and so depend on what other builds left there.
  dpkg-query -W -f='${db:Status-Status} ${binary:Package}\n' > /tmp/apt-before && \
  apt-get install -y --no-install-recommends build-essential=* python3-dev=* && \
  # Poetry runs from a venv of its own under /tmp, which strip_build_artifacts.sh removes with the
  # rest of /tmp, so neither it nor its dependencies (dulwich, virtualenv, keyring and the rest)
  # ship in the image. It still installs into /opt/venv, the active environment (VIRTUAL_ENV).
  python3 -m venv /tmp/poetry && \
  PYTHONDONTWRITEBYTECODE=1 /tmp/poetry/bin/pip install --no-cache-dir "poetry==${POETRY_VERSION}" && \
  # 2, not 4. BuildKit runs the independent stages of a target concurrently, so on the
  # heaviest one (then amd-rocm-torch: the ROCm stack plus a forced torch reinstall) this resolve
  # overlaps ort-builder's four ONNX Runtime wheels and the apt fetches. Cold-built on
  # 2026-09-08 that combination exhausted the link and poetry died with ReadTimeoutError on
  # five consecutive attempts, a different package each time and never a resolution error --
  # while the same stage built alone passed every time. Halving poetry's own connection count
  # is the part of that contention this file controls.
  PYTHONDONTWRITEBYTECODE=1 POETRY_INSTALLER_MAX_WORKERS=2 /tmp/poetry/bin/poetry install --without dev --with ml && \
  # The app's environment must not hold poetry: the build fails if it does.
  ! python3 -m pip show poetry >/dev/null 2>&1 && \
  # Remove ambiguous global ONNX Runtime installs pulled transitively. Every target
  # gets its runtime from /app/libs/<vendor> instead.
  (python3 -m pip uninstall -y onnxruntime onnxruntime-openvino onnxruntime-gpu || true) && \
  # diffq is CC BY-NC 4.0 (non-commercial). audio-separator pulls it in only for Demucs's
  # quantized models; the MDX-Net models HolyWhisper isolates vocals with never import it
  # (scripts/docker/verify_mdx_without_diffq.sh, run in every target). Left out, and the build fails if it's
  # still importable.
  python3 -m pip uninstall -y diffq && \
  python3 -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('diffq') is not None)" && \
  # openvino-telemetry sent a Google Analytics event on every `import openvino`. Without it, ovc uses
  # its own no-op stub (scripts/docker/verify_no_openvino_telemetry.sh, run in every target).
  python3 -m pip uninstall -y openvino-telemetry && \
  # Every installed package's requirements are met, apart from the ones removed on purpose above.
  # One known mismatch: torch 2.13's cuda-toolkit extras pin cuBLAS 13.1.1.3 and NVRTC 13.0.88,
  # while cuDNN and cuSOLVER pull the newest 13.x, so poetry.lock holds both and installs the newer
  # (same CUDA 13 major, ABI-compatible). Exact versions only; resolve at the RTX 5080 check.
  python3 /usr/local/build/check_requirements.py --allow-missing diffq 'onnxruntime*' openvino-telemetry \
    --allow-version-mismatch 'nvidia-cublas:==13.1.1.3.*:13.6.1.10' 'nvidia-cuda-nvrtc:==13.0.88.*:13.3.33' && \
  # UVR's torch path loads the Torch CUDA dependency set dynamically, including NCCL,
  # cuSPARSELt, and NVSHMEM. Keep the set intact even for a single-GPU model.
  /usr/local/build/strip_build_artifacts.sh
USER nobody

FROM base AS deps-cpu
USER root
# Same as deps-cuda: toolchain installed and purged inside one RUN, never a shipped layer.
RUN --mount=type=cache,target=/root/.cache \
  --mount=type=cache,target=/var/cache/apt,sharing=locked \
  --mount=type=cache,target=/var/lib/apt,sharing=locked \
  apt-get update && \
  # The packages before the toolchain: strip_build_artifacts.sh purges exactly what was added
  # since, instead of trusting apt's auto-installed marks, which live in the shared
  # /var/lib/apt cache mount and so depend on what other builds left there.
  dpkg-query -W -f='${db:Status-Status} ${binary:Package}\n' > /tmp/apt-before && \
  apt-get install -y --no-install-recommends build-essential=* python3-dev=* && \
  # Poetry runs from a venv of its own under /tmp, which strip_build_artifacts.sh removes with the
  # rest of /tmp, so neither it nor its dependencies (dulwich, virtualenv, keyring and the rest)
  # ship in the image. It still installs into /opt/venv, the active environment (VIRTUAL_ENV).
  python3 -m venv /tmp/poetry && \
  PYTHONDONTWRITEBYTECODE=1 /tmp/poetry/bin/pip install --no-cache-dir "poetry==${POETRY_VERSION}" && \
  # 2, not 4. BuildKit runs the independent stages of a target concurrently, so on the
  # heaviest one (then amd-rocm-torch: the ROCm stack plus a forced torch reinstall) this resolve
  # overlaps ort-builder's four ONNX Runtime wheels and the apt fetches. Cold-built on
  # 2026-09-08 that combination exhausted the link and poetry died with ReadTimeoutError on
  # five consecutive attempts, a different package each time and never a resolution error --
  # while the same stage built alone passed every time. Halving poetry's own connection count
  # is the part of that contention this file controls.
  PYTHONDONTWRITEBYTECODE=1 POETRY_INSTALLER_MAX_WORKERS=2 /tmp/poetry/bin/poetry install --without dev --with ml && \
  # The app's environment must not hold poetry: the build fails if it does.
  ! python3 -m pip show poetry >/dev/null 2>&1 && \
  (python3 -m pip uninstall -y onnxruntime onnxruntime-openvino onnxruntime-gpu || true) && \
  # diffq is CC BY-NC 4.0 (non-commercial). audio-separator pulls it in only for Demucs's
  # quantized models; the MDX-Net models HolyWhisper isolates vocals with never import it
  # (scripts/docker/verify_mdx_without_diffq.sh, run in every target). Left out, and the build fails if it's
  # still importable.
  python3 -m pip uninstall -y diffq && \
  python3 -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('diffq') is not None)" && \
  # openvino-telemetry sent a Google Analytics event on every `import openvino`. Without it, ovc uses
  # its own no-op stub (scripts/docker/verify_no_openvino_telemetry.sh, run in every target).
  python3 -m pip uninstall -y openvino-telemetry && \
  # Every installed package's requirements are met, apart from the ones removed on purpose above.
  # One known mismatch: torch 2.13's cuda-toolkit extras pin cuBLAS 13.1.1.3 and NVRTC 13.0.88,
  # while cuDNN and cuSOLVER pull the newest 13.x, so poetry.lock holds both and installs the newer
  # (same CUDA 13 major, ABI-compatible). Exact versions only; resolve at the RTX 5080 check.
  python3 /usr/local/build/check_requirements.py --allow-missing diffq 'onnxruntime*' openvino-telemetry \
    --allow-version-mismatch 'nvidia-cublas:==13.1.1.3.*:13.6.1.10' 'nvidia-cuda-nvrtc:==13.0.88.*:13.3.33' && \
  # Required by no installed package and never imported unguarded (transformers only sets its
  # log level in logging_setup); kernels and tomlkit come only through transformers, and Cython was
  # diffq's build-time tool. ~93MB, in this same layer.
  python3 -m pip uninstall -y transformers kernels tomlkit cuda-bindings cython && \
  # pip's openvino wheel (~183MB) is shadowed: the OpenVINO base puts its own copy first on
  # PYTHONPATH. Dropped only there; verify_openvino_versions.py then checks the base's release
  # against the one openvino-tokenizers pins.
  if [ -d /opt/intel/openvino/python/openvino ]; then python3 -m pip uninstall -y openvino; fi && \
  # Swap the CUDA-bundling torch for the CPU build, in this same layer.
  # Versions come from the installed distributions, not from parsing pyproject.toml. That
  # grep returned the raw declaration, so it only ever worked because these three happen to
  # be pinned to bare versions -- the day one becomes "^2.13.0" or a table, pip would be
  # handed `torch==^2.13.0`. importlib.metadata reports what poetry.lock actually resolved
  # and poetry just installed, which is precisely what must be replaced.
  torch_v="$(python3 -c 'import importlib.metadata as m; print(m.version("torch"))')" && \
  audio_v="$(python3 -c 'import importlib.metadata as m; print(m.version("torchaudio"))')" && \
  vision_v="$(python3 -c 'import importlib.metadata as m; print(m.version("torchvision"))')" && \
  # --no-deps alongside --force-reinstall: without it pip reinstalls torch's whole
  # dependency tree from the CPU index too, overriding versions poetry.lock resolved and
  # pinned. Only the three wheels named here are meant to be swapped.
  PYTHONDONTWRITEBYTECODE=1 python3 -m pip install --no-cache-dir --force-reinstall --no-deps \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch==${torch_v}" "torchaudio==${audio_v}" "torchvision==${vision_v}" && \
  rm -rf /opt/venv/lib/python3*/site-packages/nvidia \
    /opt/venv/lib/python3*/site-packages/triton && \
  /usr/local/build/strip_build_artifacts.sh

# Stage 4: ONNX Runtime variants, built once and copied per target.
# Keeping these in a discarded builder means no target carries another vendor's runtime.
USER nobody

# base, not deps-cuda: this stage only pip-installs three ONNX Runtime wheels into /out and
# every target then COPYs from it. Inheriting deps-cuda made CPU, Intel and Intel-XPU
# builds materialize the ~3.3GB CUDA dependency layer purely as a build-graph dependency of
# a stage whose output does not use it.
FROM base AS ort-builder
USER root
RUN --mount=type=cache,target=/root/.cache \
  mkdir -p /out/cpu /out/nvidia /out/intel && \
  python3 -m pip install --no-cache-dir "onnxruntime~=1.27.0" --target /out/cpu --no-dependencies && \
  python3 -m pip install --no-cache-dir "onnxruntime-gpu~=1.29.0" --target /out/nvidia --no-dependencies && \
  python3 -m pip install --no-cache-dir "onnxruntime-openvino~=1.24.0" --target /out/intel --no-dependencies && \
  { find /out -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true; }
# The `|| true` is braced around the find alone. Unbraced it applied to the whole && chain,
# because `||` binds looser than `&&`: a failed onnxruntime install then produced a
# *successful* build with an empty /out, which the cpu, intel, nvidia and nvidia-intel
# targets copy from. A missing provider surfaces at runtime as a silent CPU fallback.

# Stage 4: Vendor system layers.
USER nobody

# The CUDA runtime (both majors, CTranslate2 needs libcublas.so.12 while torch ships cu13) and the
# Intel compute runtime are installed in the base images (os-*-cuda, os-openvino*), so these stages
# only check what the dependency install left in place.
FROM deps-cuda AS sys-cuda

FROM deps-cpu AS sys-intel
USER root
# The base image's OpenVINO Python packages come first on PYTHONPATH; fail here if they are
# not the pinned wheels, instead of shipping an image that imports another version.
RUN python3 /usr/local/build/verify_openvino_versions.py
USER nobody

FROM sys-cuda AS sys-nvidia-intel
USER root
RUN python3 /usr/local/build/verify_openvino_versions.py
USER nobody

# NVIDIA plus Intel, the base of the full target. HolyWhisper ships no AMD (ROCm) build: no AMD
# host has been available to validate one, so AMD GPUs use the cpu image for now.
FROM sys-nvidia-intel AS sys-full

# Stage 5: Shippable targets. /app/libs/cpu is present in every one -- it is the
# fallback modules/core/bootstrap.py resolves to when a vendor runtime is absent.

# Stage 5b: WhisperX's segregated stack, built once and copied into every target that
# ships it. WhisperX pins an older transformers/huggingface-hub than the rest of the app,
# which is why it lives in its own directory that is prepended to sys.path in the worker.
FROM base AS whisperx-libs
USER root
COPY docker/requirements/whisperx.lock.txt /tmp/whisperx.lock.txt
RUN --mount=type=cache,target=/root/.cache \
  mkdir -p /out/whisperx && \
  PYTHONDONTWRITEBYTECODE=1 python3 -m pip install --no-cache-dir --require-hashes --no-deps \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --target /out/whisperx \
  -r /tmp/whisperx.lock.txt && \
  # --no-deps means pip never checks the lock is consistent, so check it here, before the
  # duplicated torch stack below is removed. A lock with one package of a family bumped
  # (opentelemetry-api without opentelemetry-sdk) fails the build instead of shipping.
  python3 /usr/local/build/check_requirements.py --path /out/whisperx && \
  rm -f /tmp/whisperx.lock.txt && \
  # Reuse the image's torch stack instead of WhisperX's bundled CPU copy. The lock pins
  # torch 2.8.0+cpu, which is both ~1.2GB of duplication and the reason WhisperX could
  # only ever run on the CPU ("Torch not compiled with CUDA enabled"). The directory is
  # prepended to sys.path, so deleting these lets the import fall through to the image's
  # CUDA build while WhisperX keeps its own pinned transformers and huggingface-hub --
  # the actual reason it is segregated.
  # Only the exact duplicates go: torch_audiomentations, torch_pitch_shift, torchcodec
  # and torchmetrics are WhisperX's own and a `torch*` glob would take them too.
  rm -rf /out/whisperx/torch /out/whisperx/torch-*.dist-info \
  /out/whisperx/torchaudio /out/whisperx/torchaudio-*.dist-info \
  /out/whisperx/torchvision /out/whisperx/torchvision-*.dist-info \
  /out/whisperx/triton /out/whisperx/triton-*.dist-info \
  /out/whisperx/functorch /out/whisperx/torchgen /out/whisperx/nvidia
USER nobody

FROM deps-cpu AS cpu
ENV WHISPER_IMAGE_EDITION=cpu
# Vocal separation is off on the CPU (set ENABLE_VOCAL_SEPARATION=true to turn it on).
ENV ENABLE_VOCAL_SEPARATION=false
COPY --from=ort-builder /out/cpu /app/libs/cpu
USER root
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]

FROM sys-intel AS intel
ENV WHISPER_IMAGE_EDITION=intel
# Intel defaults: the OpenVINO engine on the best Intel device, with word timing, and vocal
# separation (intel-xpu inherits all four). Each can be set otherwise at run time.
ENV ASR_ENGINE=INTEL-WHISPER ASR_DEVICE=AUTO INTEL_WORD_TIMESTAMPS=true ENABLE_VOCAL_SEPARATION=true
COPY --from=ort-builder /out/cpu /app/libs/cpu
COPY --from=ort-builder /out/intel /app/libs/intel
USER root
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]

FROM sys-cuda AS nvidia
ENV WHISPER_IMAGE_EDITION=nvidia
ENV ENABLE_VOCAL_SEPARATION=true
COPY --from=ort-builder /out/cpu /app/libs/cpu
COPY --from=ort-builder /out/nvidia /app/libs/nvidia
USER root
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_uvr_cuda_provider.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]

FROM sys-nvidia-intel AS nvidia-intel
ENV WHISPER_IMAGE_EDITION=nvidia-intel
ENV ENABLE_VOCAL_SEPARATION=true
COPY --from=ort-builder /out/cpu /app/libs/cpu
COPY --from=ort-builder /out/nvidia /app/libs/nvidia
COPY --from=ort-builder /out/intel /app/libs/intel
USER root
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_uvr_cuda_provider.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]

# Stage 7: NVIDIA + WhisperX -- CUDA acceleration with speaker diarization. This is the
# NVIDIA-only WhisperX option; `full` ships WhisperX as well, alongside every other vendor's
# runtime. WhisperX runs on CUDA in both because they reuse this image's torch rather than
# the CPU build its lock pins.
FROM sys-cuda AS nvidia-whisperx
ENV WHISPER_IMAGE_EDITION=nvidia-whisperx
ENV ENABLE_VOCAL_SEPARATION=true
COPY --from=ort-builder /out/cpu /app/libs/cpu
COPY --from=ort-builder /out/nvidia /app/libs/nvidia
COPY --from=whisperx-libs /out/whisperx /app/libs/whisperx
ENV WHISPERX_LIB_PATH=/app/libs/whisperx
USER root
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_uvr_cuda_provider.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh
# Same executable-stack audit the full target runs; WhisperX ships the libraries it covers.
RUN /usr/local/build/clear_execstack.sh
USER root
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]

# Stage 9: Intel with XPU PyTorch -- opt-in, because the XPU torch build plus Intel's
# oneAPI/SYCL runtime adds ~6GB (5.2GB -> ~11.2GB) and only accelerates the torch-based
# engines. INTEL-WHISPER (OpenVINO) and UVR (onnxruntime-openvino) do not use torch, so
# the plain `intel` target stays lean for the engines most Intel deployments actually run.
# Only viable on an Intel-only image: one interpreter can hold one torch build, and the
# CUDA-bearing targets need theirs.
FROM intel AS intel-xpu
ENV WHISPER_IMAGE_EDITION=intel-xpu
USER root
RUN --mount=type=cache,target=/root/.cache /usr/local/build/install_xpu_torch.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]

# Stage 10: NVIDIA and Intel in one image, plus WhisperX. Supported, but the wrong default for a
# host whose hardware IS known: every capability it offers is available from a smaller,
# purpose-built target above, and it is by far the largest. Its reason to exist is a host
# whose hardware is not known ahead of time, or one image serving a mixed fleet -- which is
# also why it carries the unsuffixed `latest` tag in .github/workflows/ci.yml. Matches the
# "Which Image Should I Pick?" guidance in README.md; keep the two in step.
FROM sys-full AS full
ENV WHISPER_IMAGE_EDITION=full
ENV ENABLE_VOCAL_SEPARATION=true
COPY --from=ort-builder /out/cpu /app/libs/cpu
COPY --from=ort-builder /out/nvidia /app/libs/nvidia
COPY --from=ort-builder /out/intel /app/libs/intel
COPY --from=whisperx-libs /out/whisperx /app/libs/whisperx
ENV WHISPERX_LIB_PATH=/app/libs/whisperx
USER root
RUN /usr/local/build/verify_ort_provider_links.sh
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_uvr_cuda_provider.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh
RUN /usr/local/build/clear_execstack.sh
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]
