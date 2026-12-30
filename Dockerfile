# Each image starts from one of HolyWhisper's prebuilt base images (docker/base.Dockerfile,
# docs/BASE_IMAGES.md): the flattened runtime base with its Ubuntu packages from a snapshot.ubuntu.com
# date, /opt/venv and, per flavour, the CUDA and Intel runtimes; and FFmpeg. They're rebuilt weekly,
# so a normal build fetches no Ubuntu packages except the wheel toolchain each deps stage installs
# and purges. Dependabot moves these digests when a weekly build moves its -latest tag.
# OS_BASE picks the flavour per target: os-ubuntu (cpu), os-ubuntu-cuda (nvidia),
# os-openvino (intel), os-openvino-cuda (nvidia-intel, full).
ARG OS_BASE=os-openvino

FROM ghcr.io/mandopatriot/holywhisper-base:ubuntu-latest@sha256:b3c55afc166e634b812a26867e48a90433c63b5f0b69b5096efd264d985296eb AS os-ubuntu
FROM ghcr.io/mandopatriot/holywhisper-base:ubuntu-cuda-latest@sha256:8d5154aa4f32660e8c5068ef10c91cb02d6e66d4870f68f63859bf13fe8c8d86 AS os-ubuntu-cuda
FROM ghcr.io/mandopatriot/holywhisper-base:openvino-2026.5.1-latest@sha256:58861f686a1489976b0e6f072fbde9d34f6a2b53a6fa24fcac40d7643b2f4f8e AS os-openvino
FROM ghcr.io/mandopatriot/holywhisper-base:openvino-2026.5.1-cuda-latest@sha256:14cf05942bb9877d7d840b1ff4e9148725b1a20bcd250163a7b2da369c77ee00 AS os-openvino-cuda
FROM ghcr.io/mandopatriot/holywhisper-base:ffmpeg-9.0.3-latest@sha256:e41004924ab091f100e3f6682ce5f1f6944682c5da4e018db31edc3736cab5c8 AS ffmpeg-bin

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

# Every image inherits this. It asks whether the server takes jobs and does no model work.
HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=60s \
  CMD ["wget", "-qO", "/dev/null", "http://127.0.0.1:9000/health"]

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
# No usage reports from huggingface_hub (its telemetry pings).
ENV HF_HUB_DISABLE_TELEMETRY=1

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
  # One worker. poetry.lock holds two versions of nvidia-cublas and nvidia-cuda-nvrtc that write the same
  # paths, and poetry sorts them next to each other: with two workers both wrote libnvrtc.so.13 at once and
  # left a mixture of the two. One after the other, the newer version is written last.
  # verify_package_files.py checks that in every target.
  PYTHONDONTWRITEBYTECODE=1 POETRY_INSTALLER_MAX_WORKERS=1 /tmp/poetry/bin/poetry install --without dev --with ml && \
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
  # One worker. poetry.lock holds two versions of nvidia-cublas and nvidia-cuda-nvrtc that write the same
  # paths, and poetry sorts them next to each other: with two workers both wrote libnvrtc.so.13 at once and
  # left a mixture of the two. One after the other, the newer version is written last.
  # verify_package_files.py checks that in every target.
  PYTHONDONTWRITEBYTECODE=1 POETRY_INSTALLER_MAX_WORKERS=1 /tmp/poetry/bin/poetry install --without dev --with ml && \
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
  # Required by no installed package on the CPU build of torch; Cython was diffq's build-time tool.
  python3 -m pip uninstall -y cuda-bindings cython && \
  # pip's openvino wheel (~183MB) is shadowed: the OpenVINO base puts its own copy first on
  # PYTHONPATH. Dropped only there; verify_openvino_versions.py then checks the base's release
  # against the one openvino-tokenizers pins.
  # The cpu image keeps the wheel, INTEL-WHISPER runs on a CPU too. Its GPU and NPU plugins (~61MB)
  # go: they need Intel's drivers, which only the OpenVINO base has.
  if [ -d /opt/intel/openvino/python/openvino ]; then python3 -m pip uninstall -y openvino; \
  else rm -f /opt/venv/lib/python3*/site-packages/openvino/libs/libopenvino_intel_gpu_plugin.so \
    /opt/venv/lib/python3*/site-packages/openvino/libs/libopenvino_intel_npu_plugin.so \
    /opt/venv/lib/python3*/site-packages/openvino/libs/cache.json; fi && \
  # Swap the CUDA-bundling torch for the CPU build, in this same layer.
  # Versions come from the installed distributions, not from parsing pyproject.toml. That
  # grep returned the raw declaration, so it only ever worked because these two happen to
  # be pinned to bare versions -- the day one becomes "^2.13.0" or a table, pip would be
  # handed `torch==^2.13.0`. importlib.metadata reports what poetry.lock actually resolved
  # and poetry just installed, which is precisely what must be replaced.
  torch_v="$(python3 -c 'import importlib.metadata as m; print(m.version("torch"))')" && \
  vision_v="$(python3 -c 'import importlib.metadata as m; print(m.version("torchvision"))')" && \
  # --no-deps alongside --force-reinstall: without it pip reinstalls torch's whole
  # dependency tree from the CPU index too, overriding versions poetry.lock resolved and
  # pinned. Only the two wheels named here are meant to be swapped.
  PYTHONDONTWRITEBYTECODE=1 python3 -m pip install --no-cache-dir --force-reinstall --no-deps \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch==${torch_v}" "torchvision==${vision_v}" && \
  rm -rf /opt/venv/lib/python3*/site-packages/nvidia \
    /opt/venv/lib/python3*/site-packages/triton && \
  /usr/local/build/strip_build_artifacts.sh

# Stage 4: ONNX Runtime variants, built once and copied per target.
# Keeping these in a discarded builder means no target carries another vendor's runtime.
USER nobody

# base, not deps-cuda: this stage only pip-installs three ONNX Runtime wheels into /out and
# every target then COPYs from it. Inheriting deps-cuda made CPU and Intel
# builds materialize the ~3.3GB CUDA dependency layer purely as a build-graph dependency of
# a stage whose output does not use it.
FROM base AS ort-builder
USER root
RUN --mount=type=cache,target=/root/.cache \
  mkdir -p /out/cpu /out/nvidia /out/intel && \
  python3 -m pip install --no-cache-dir "onnxruntime~=1.27.0" --target /out/cpu --no-dependencies && \
  python3 -m pip install --no-cache-dir "onnxruntime-gpu~=1.29.0" --target /out/nvidia --no-dependencies && \
  python3 -m pip install --no-cache-dir "onnxruntime-openvino~=1.24.0" --target /out/intel --no-dependencies && \
  # onnxruntime-openvino holds OpenVINO's libraries three times (~66MB too much). The intel image gets them
  # once, the NVIDIA images take /out/intel as it is for now.
  cp -a /out/intel /out/intel-once && /usr/local/build/drop_library_copies.sh /out/intel-once/onnxruntime/capi && \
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

FROM deps-cpu AS cpu
ENV WHISPER_IMAGE_EDITION=cpu
# Vocal separation is off on the CPU (set ENABLE_VOCAL_SEPARATION=true to turn it on).
ENV ENABLE_VOCAL_SEPARATION=false
COPY --from=ort-builder /out/cpu /app/libs/cpu
USER root
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_audio_decoding.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh \
  && python3 -B /usr/local/build/verify_package_files.py --removed nvidia --removed triton \
    --gone openvino/libs/libopenvino_intel_gpu_plugin.so --gone openvino/libs/libopenvino_intel_npu_plugin.so \
    --gone openvino/libs/cache.json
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
# separation. Each can be set otherwise at run time.
ENV ASR_ENGINE=INTEL-WHISPER ASR_DEVICE=AUTO INTEL_WORD_TIMESTAMPS=true ENABLE_VOCAL_SEPARATION=true
COPY --from=ort-builder /out/cpu /app/libs/cpu
COPY --from=ort-builder /out/intel-once /app/libs/intel
USER root
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_audio_decoding.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh \
  && python3 -B /usr/local/build/verify_package_files.py --removed nvidia --removed triton --copies onnxruntime/capi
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
  && /usr/local/build/verify_audio_decoding.sh \
  && /usr/local/build/verify_uvr_cuda_provider.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh \
  && python3 -B /usr/local/build/verify_package_files.py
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
  && /usr/local/build/verify_audio_decoding.sh \
  && /usr/local/build/verify_uvr_cuda_provider.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh \
  && python3 -B /usr/local/build/verify_package_files.py
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]

# Stage 10: NVIDIA and Intel in one image. Supported, but the wrong default for a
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
USER root
RUN /usr/local/build/verify_ort_provider_links.sh
RUN /usr/local/build/strip_build_artifacts.sh && /usr/local/build/verify_mdx_without_diffq.sh \
  && /usr/local/build/verify_audio_decoding.sh \
  && /usr/local/build/verify_uvr_cuda_provider.sh \
  && /usr/local/build/verify_no_openvino_telemetry.sh
RUN /usr/local/build/clear_execstack.sh && python3 -B /usr/local/build/verify_package_files.py
ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]
EXPOSE 9000
# The commit this image was built from (shown as "build" in / and /status). Last, so a new
# commit rebuilds only this layer.
ARG WHISPER_BUILD=""
ENV WHISPER_BUILD=${WHISPER_BUILD}
CMD ["python3", "holywhisper.py"]
