# Setup Guide

> **Network exposure:** with `-p 9000:9000` / `"9000:9000"` the service is reachable from other machines. In that case always set `ADMIN_API_KEY`. It protects task history and live text, settings, purge and log download. Without it `API_KEY` protects them, and with neither only an Origin/Referer check does. `API_KEY` protects `/status`, transcription and language detection. Set it too only when every client can send a key. The HolySubtitles plugin can, from its version 2.2.0 on. Bazarr's Whisper provider can't, so with Bazarr leave `API_KEY` empty and keep port 9000 on your own network. Startup logs a warning for each group that no key protects. Publish `127.0.0.1:9000:9000` to keep the service local. The bundled `docker-compose.yml` passes `API_KEY` and `ADMIN_API_KEY` through from `.env` or the shell. If you use your own Compose file, list them under `environment:` too: a value in `.env` alone never reaches the container.
>
> **Opening the dashboard by a real domain name:** without a key, `http://whisper.example.org:9000` shows the live view, and the history and the settings answer `403` until you set `TRUSTED_HOSTS=whisper.example.org`. An IP address, a container name, a name ending in `.lan` or `.local`, and https through a proxy that passes the name on (`proxy_set_header Host $http_host;` in nginx, Caddy does it by itself) need nothing. Neither do Bazarr and the HolyArrs plugin, whatever name they use.

## Prerequisites

- An Intel GPU (Arc, or the integrated graphics of an 11th-generation Core processor or newer), an NVIDIA GPU, or only a CPU
- Windows 11 (WSL2) or Linux (Ubuntu 22.04+)
- Intel NPU drivers installed (for NPU acceleration)
- The NVIDIA Container Toolkit installed (for an NVIDIA GPU)
- Docker 23 or newer, with the Compose plugin

## Installation

### Method 1: GitHub Container Registry (Recommended)

Create the two persistent folders, so task history, telemetry and model downloads survive restarts and updates. Pass your own user as `PUID` and `PGID` (`id -u`, `id -g`): at start the container gives `data` and `model_cache` to that user, adds the groups of any `/dev/dri` and `/dev/accel` nodes it was given, then runs the service as that user with no capabilities and no-new-privs. No `sudo chown` or `--group-add` is needed:

```bash
mkdir -p data model_cache
```

`PUID` and `PGID` can't be 0. If you're logged in as root, put the ID of a normal user, such as 1000, in place of `$(id -u)` and `$(id -g)` in the commands below.

Without `PUID` the service runs as `nobody` (65534). A container started with `--user` (or compose's `user:`) as a non-root user runs as that user unchanged, as in 1.x, and then needs `--group-add` for the GPU and folders that user can write. The entrypoint needs Docker's default `CHOWN`, `SETUID` and `SETGID` capabilities; use `--user` under rootless Docker or Podman.

The commands below publish port 9000 on every interface, so they pass `ADMIN_API_KEY` from your shell, and refuse to start if it's unset. Set it first, for example:

```bash
export ADMIN_API_KEY="$(openssl rand -hex 32)"   # keep it, the settings page asks for it
```

If `openssl` fails, the key stays empty and the `docker run` below stops with "ADMIN_API_KEY: set it first" instead of starting without it. If every client can send a key, add `-e API_KEY=...` with a second one. Bazarr can't. The HolySubtitles plugin can, from 2.2.0 on. To keep the service on this machine only, publish `127.0.0.1:9000:9000`.

CPU-only (works on any host; the service auto-detects hardware and falls back to CPU when no accelerator device is mapped):

```bash
docker run -d --name whisper-pro-asr --restart unless-stopped -p 9000:9000 -e PUID="$(id -u)" -e PGID="$(id -g)" \
  -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --tmpfs /tmp/whisper:size=2G --tmpfs /tmp/numba-cache:size=128M \
  -v "$(pwd)/data:/app/data" -v "$(pwd)/model_cache:/app/model_cache" \
  ghcr.io/mandopatriot/holywhisper:cpu
```

If the container logs that it couldn't give a folder to `PUID:PGID` (NFS with root_squash, SMB, a read-only mount), make that folder writable by that user on the host.

Intel iGPU/Arc hosts (GPU-only, no NPU), only if `/dev/dri` exists on the host:

```bash
docker run -d --name whisper-pro-asr --restart unless-stopped -p 9000:9000 --device /dev/dri -e PUID="$(id -u)" -e PGID="$(id -g)" \
  -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --tmpfs /tmp/whisper:size=2G --tmpfs /tmp/numba-cache:size=128M \
  -v "$(pwd)/data:/app/data" -v "$(pwd)/model_cache:/app/model_cache" \
  ghcr.io/mandopatriot/holywhisper:intel
```

Intel NPU hosts, only if `/dev/dri` and `/dev/accel` exist on the host:

```bash
docker run -d --name whisper-pro-asr --restart unless-stopped -p 9000:9000 --device /dev/accel --device /dev/dri -e PUID="$(id -u)" -e PGID="$(id -g)" \
  -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --tmpfs /tmp/whisper:size=2G --tmpfs /tmp/numba-cache:size=128M \
  -v "$(pwd)/data:/app/data" -v "$(pwd)/model_cache:/app/model_cache" \
  ghcr.io/mandopatriot/holywhisper:intel
```

NVIDIA hosts, only with the NVIDIA Container Toolkit installed:

```bash
docker run -d --name whisper-pro-asr --restart unless-stopped -p 9000:9000 --gpus all -e PUID="$(id -u)" -e PGID="$(id -g)" \
  -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --tmpfs /tmp/whisper:size=2G --tmpfs /tmp/numba-cache:size=128M \
  -v "$(pwd)/data:/app/data" -v "$(pwd)/model_cache:/app/model_cache" \
  ghcr.io/mandopatriot/holywhisper:nvidia
```

### Check that the Intel GPU is used

The `intel` image's driver supports Arc cards and the integrated graphics of 11th-generation Core processors (Tiger Lake, Rocket Lake) and newer, the N100 family included. Older integrated graphics, such as the UHD 630, don't work with it, so use the `cpu` image there.

When the GPU can be used, the startup log (`docker logs whisper-pro-asr`) has these lines, the first one with your GPU's name:

```text
Pipeline target               : Intel(R) UHD Graphics (iGPU)
ASR Runtime                   : OpenVINO (GPU)
Resource Pool                 : GPU
OpenVINO devices              : CPU, GPU
```

The last line is the one to check. If it lists only `CPU`, the GPU can't be used, whatever the other lines say. Either the graphics are too old, or the container user can't open `/dev/dri`.

Then transcribe a short file, and read `/status` within 5 minutes, before the idle model is unloaded:

```bash
curl -F "audio_file=@clip.wav" "http://localhost:9000/asr?output=srt"
curl http://localhost:9000/status
```

With `API_KEY` set, add `-H "X-API-Key: ${API_KEY}"` to both.

In `hardware_units`, the GPU's `asr_execution` should be `"device": "Intel GPU"` with `"fallback": false` and `"measured": true`. `uvr_execution` says the same for vocal isolation. `"measured": false` means no model is loaded, so it only repeats the settings.

Integrated graphics use system RAM. By default the transcription worker restarts itself between requests once it holds 5500 MiB of it, and `INTEL_WORKER_GPU_MEM_LIMIT_MB` changes that ([REFERENCE](REFERENCE.md#configuration-reference)). HolyWhisper has no measured speed for integrated graphics yet.

### Method 2: Local Build

Get the code, create the two folders, and put an admin key in `.env`:

```bash
git clone https://github.com/mandopatriot/HolyWhisper.git
cd HolyWhisper
mkdir -p data model_cache
echo "ADMIN_API_KEY=$(openssl rand -hex 32)" >> .env   # the settings page asks for it
```

The service runs as user and group 1000. If yours are others (`id -u`, `id -g`), add `USER_ID=` and `GROUP_ID=` lines with them to `.env`. They can't be 0.

Record the hardware target in `.env`. The audit finds the right one:

```bash
scripts/audit_hardware.sh --env            # Linux; or scripts/audit_hardware.ps1 -Env on Windows/WSL2
```

To choose it yourself, run this instead of the audit, with your target. The last `BUILD_TARGET` line in `.env` wins:

```bash
echo "BUILD_TARGET=cpu" >> .env            # cpu | intel | nvidia | nvidia-intel | full
```

Then build and start it with the target's overlay file. The base file alone passes no GPU to the container:

```bash
(
# Any Intel target also needs compose/docker-compose.intel-npu.yml when NPU preprocessing is
# wanted, because `devices:` is mandatory in Compose and /dev/accel cannot be listed
# unconditionally.
# Read only BUILD_TARGET, without executing .env. `. ./.env` runs the whole file as
# shell and exports every variable in it; the one value needed here is the target the
# override filename interpolates. Compose still reads .env itself for the container.
BUILD_TARGET="$(sed -n 's/^[[:space:]]*BUILD_TARGET[[:space:]]*=[[:space:]]*//p' .env | tail -n1 | tr -d '\"'\''\r')"
case "$BUILD_TARGET" in
  cpu|intel|nvidia|nvidia-intel|full) ;;
  *) echo "BUILD_TARGET in .env is missing or unsupported: '$BUILD_TARGET'" >&2; exit 1 ;;
esac
OVERLAYS="-f compose/docker-compose.${BUILD_TARGET}.yml"
# Add the NPU passthrough only on an Intel-bearing target whose host actually has one.
case "$BUILD_TARGET" in
  intel|nvidia-intel|full)
    [ -e /dev/accel ] && OVERLAYS="$OVERLAYS -f compose/docker-compose.intel-npu.yml" ;;
esac
docker compose -f docker-compose.yml $OVERLAYS up -d --build
)
```

Give every later `docker compose up` the same `-f` files. Without them the container starts again without the GPU.

`docker-compose.yml` passes only the settings it lists into the container. For a line with `${NAME:-...}`, set the value in `.env`. For a line with a fixed value, change it in `docker-compose.yml`. To use any other setting, add a line for it under `environment:`. The subtitle layout (`SUBTITLE_DEFAULT_LAYOUT`, `SUBTITLE_MAX_LINE_WIDTH`, `SUBTITLE_MAX_LINES`, `SUBTITLE_LAYOUT_WORDS`) and the hallucination filters (`HALLUCINATION_REPETITION_THRESHOLD`, `SPEECH_CHECK`) are listed with their defaults.

The audit verifies NVIDIA availability with both `nvidia-smi` and a real Docker GPU
probe. This is authoritative even when a Docker daemon configuration file does not list
an `nvidia` runtime explicitly.

Device passthrough differs per vendor, so it lives in a per-target override file rather
than the base compose. Merge the one matching `BUILD_TARGET`, as the commands above do.

Sizes are uncompressed on-disk (`docker images`); a registry reports a smaller
compressed number.

| Target | Override file | Size |
| :--- | :--- | ---: |
| `cpu` | `compose/docker-compose.cpu.yml` | ~4.9 GB |
| `intel` | `compose/docker-compose.intel.yml` | ~5.2 GB |
| `nvidia` | `compose/docker-compose.nvidia.yml` | ~17.5 GB |
| `nvidia-intel` | `compose/docker-compose.nvidia-intel.yml` | ~17.9 GB |
| `full` | `compose/docker-compose.full.yml` | NVIDIA and Intel ONNX Runtime in one image |
| AMD GPUs | — | Not supported for now: use `cpu`. |

The `Dockerfile` also supports direct target builds. Each target starts from a prebuilt
base image ([BASE_IMAGES.md](BASE_IMAGES.md)), picked with `OS_BASE`: `os-ubuntu` for `cpu`,
`os-ubuntu-cuda` for `nvidia`, `os-openvino` (the default) for `intel`,
and `os-openvino-cuda` for `nvidia-intel` and `full`. The Compose overrides
set it for you:

```bash
docker buildx build --load --target intel -t holywhisper:intel .
docker buildx build --load --target cpu --build-arg OS_BASE=os-ubuntu -t holywhisper:cpu .
```

Production targets remove build-only bytecode caches and static archives in the same
Docker layer that creates them. Verify a completed image with
`scripts/docker/verify_no_build_artifacts.sh` through `docker run`.
Each production target performs a final post-copy purge, so shipped images contain no
Python bytecode caches or static link archives from shared/vendor runtime layers.

CUDA targets intentionally retain Torch's complete CUDA dependency set, including NCCL,
cuSPARSELt, and NVSHMEM, because UVR loads those libraries dynamically, including in
single-GPU deployments.

Using the base file alone starts the container with **no accelerator passthrough**.

Models are not baked into the images; the first start downloads them into `./model_cache`
(see the *Runtime model provisioning note* below) and later starts reuse them.

Build cache behavior note (Windows/WSL2): `docker-compose.yml` is configured with a persistent local BuildKit cache directory (`.buildx-cache`) so repeated `docker compose build` runs can reuse prior layers reliably.

To verify cache reuse explicitly:

```bash
docker compose build --progress=plain
```

You should see `CACHED` for unchanged steps after the first successful build.

Optional timezone overrides for `docker-compose.yml` can be set via a local `.env` file:

```bash
TZ=America/New_York
```

This controls the container timezone (`TZ`) without editing compose YAML. `USER_ID` and `GROUP_ID` in `.env` become the service's `PUID` and `PGID`. Intel hosts don't need `HOST_INTEL_RENDER_GID`, which the audit also writes: the entrypoint adds the render nodes' group itself (the compose overrides' `group_add` is then redundant but harmless).

**Automatic permission fix**: The `init-permissions` service in `docker-compose.yml` runs once on every `docker compose up`, fixing bind-mount ownership so the runtime user can write task history and model cache (the image's entrypoint does the same for `PUID:PGID`, so it then finds nothing to change). This ensures history persists across image updates and stack redeployments without any manual intervention.

For local quality runs, `docker/Dockerfile.test` uses BuildKit cache mounts for `apt`, `pip`, `poetry`, `npm`, and Playwright browser downloads to speed repeated builds. Keep Docker BuildKit enabled.

**Note**: The system automatically detects NVIDIA CUDA, Intel GPU, and Intel NPU resources. Manual device selection (`ASR_DEVICE`) is optional; Intel NPUs accelerate vocal isolation rather than Whisper ASR.

**NVIDIA with Compose**: install the NVIDIA Container Toolkit on the host and set `BUILD_TARGET=nvidia` in `.env`. The NVIDIA overlay passes the GPU to the container:

```bash
docker compose -f docker-compose.yml -f compose/docker-compose.nvidia.yml up -d --build
```

Set `NVIDIA_VISIBLE_DEVICES` in `.env` if you need to target specific GPUs (for example `NVIDIA_VISIBLE_DEVICES=0`).

**Intel with Compose**: set `BUILD_TARGET=intel` in `.env`. The Intel overlay passes `/dev/dri` to the container:

```bash
docker compose -f docker-compose.yml -f compose/docker-compose.intel.yml up -d --build
```

If the host has `/dev/accel` (an NPU), add `-f compose/docker-compose.intel-npu.yml` before `up`. With `PUID` set no `group_add` is needed; with `user:` add the render group as `group_add` (`stat -c '%g' /dev/dri/renderD* | head -n 1`). There is no overlay for Windows 11 / WSL2. There, use the device lines from the example in [REFERENCE.md](REFERENCE.md#-quick-start).

**Intel telemetry container-access note (Ubuntu 24.04)**: Hardware telemetry tools need additional low-level visibility beyond device-node passthrough.

- `intel_gpu_top` requires Intel DRM access plus performance-counter capability (`PERFMON` preferred; `SYS_ADMIN` fallback for older runtimes).
- `pid: host` and `privileged: true` improve PMU/sysfs compatibility when telemetry or OpenVINO enumeration is blocked by container isolation.
- NPU busy-time telemetry requires read-only sysfs visibility so `npu_busy_time` or `npu_busy_time_us` counters are visible from inside the container.
- No extra host package installs are required. Intel telemetry CLI tooling is bundled automatically in the container image, with runtime fallback to sysfs-delta probing when optional tools are unavailable.

For Linux Intel hosts, prefer `/dev/dri:/dev/dri` and `/dev/accel:/dev/accel` directory mappings instead of a single `/dev/accel/accel0` node so multi-GPU and multi-NPU systems stay visible to runtime discovery.

With `docker run`, add these flags to the command from Method 1 for the same access:

```text
--pid=host --privileged --cap-add=PERFMON --cap-add=SYS_ADMIN
-v /sys:/sys:ro -v /sys/class/accel:/sys/class/accel:ro
-v /sys/bus/pci/drivers/intel_vpu:/sys/bus/pci/drivers/intel_vpu:ro
```

**Production persistence note**: The runtime writes history/telemetry to `/app/data` by default. Keep `./data:/app/data` mounted so tasks survive restarts and image updates. The `init-permissions` init container guarantees the directory is writable by the configured UID/GID on every deployment.

**History compatibility note**: Default mapping remains `./data:/app/data`. If a prior setup wrote history into `./data`, runtime can import from legacy candidates automatically; you can also set `WHISPER_LEGACY_STATE_DIR` (default `/app/state-legacy`) explicitly if needed.

**Intel detection note**: The runtime treats OpenVINO device enumeration as authoritative for runnable Intel GPU/NPU scheduler units. Linux nodes (`/dev/accel/accel0`, `/dev/dri`) are still reported in startup diagnostics, but node visibility alone no longer registers Intel units for scheduling; OpenVINO must report `NPU`/`GPU` inside the container.

**Intel diagnostics note**: Startup logs now include deeper Intel probes to pinpoint why OpenVINO may still report `devices=['CPU']`:

- `OpenVINO target probe`: direct `FULL_DEVICE_NAME` probes for `GPU`, `GPU.0`, `NPU`, `NPU.0` with per-target errors.
- `Intel process security`: `uid/gid/groups`, effective Linux capabilities (`CapEff`), and seccomp mode.
- `Intel runtime env`: key variables (`INTEL_OPENVINO_DIR`, `LD_LIBRARY_PATH`, `LIBVA_DRIVER_NAME`, `ZE_AFFINITY_MASK`, `OCL_ICD_VENDORS`).
- `Intel node details`: mode/uid/gid for `/dev/accel/*` and `/dev/dri/renderD*`.
- `Intel sysfs`: vendor/device/driver mapping from `/sys/class/drm/renderD*/device` and `/sys/class/accel/accel*/device`.

Deep OpenVINO target probing (`GPU/GPU.0/NPU/NPU.0`) is **disabled by default** to avoid crash loops on some driver/plugin combinations. Enable only when explicitly troubleshooting: add `- INTEL_DEEP_OV_PROBE=true` under `environment:` in `docker-compose.yml`, then recreate the container.

If nodes are visible but `OpenVINO target probe` reports GPU/NPU unavailable, the blocker is usually host kernel driver exposure or container security policy rather than ONNX provider injection.

## AMD GPUs

HolyWhisper ships no AMD (ROCm) image for now: no AMD host has been available to validate
one. On an AMD host, run the `cpu` image. The detection code is still in the service: with
`/dev/kfd` and `/dev/dri` mapped into the container it can report the AMD GPU on the status page,
but nothing runs on it. Without those mappings it isn't seen at all.

## Runtime notes

**Intel telemetry note**: Real Intel GPU/NPU utilization in dashboard hardware charts uses native Linux sysfs counters first, then Intel-native CLI probes (`intel_gpu_top` and `nputop`), then Windows performance counters, and only then compatibility inference values. Runtime resolves Intel sysfs metric nodes dynamically (instead of assuming `card0`/`accel0`) and accepts decimal/percent-style utilization payloads, reducing false `0%` GPU readings and `0/100` NPU oscillation. Synthetic fallback activity is stage-gated and only reports busy during actual UVR or inference/language-detection accelerator stages; initialization, standardization, uploads, and other non-accelerator stages stay at `0%`.

Runtime now performs an automatic telemetry self-check during startup and logs `[intel-telemetry] Runtime diagnostics` with:

- Device-node visibility (`/dev/dri`, `/dev/accel`, `/dev/dxg`)
- Sysfs visibility (`/sys/class/drm`, `/sys/class/accel`, `/sys/bus/pci/drivers/intel_vpu`)
- Intel telemetry tool availability (`intel_gpu_top`, `nputop`/`npu-top`, `timeout`)

These diagnostics are generated automatically after update with no host-side setup steps.

`intel_gpu_top` integration details:

- Probe execution is bounded: runtime wraps `intel_gpu_top` with GNU `timeout` (when available) so JSON sampling exits cleanly instead of hanging indefinitely.
- Non-zero timeout exits with stdout payload are treated as valid samples (for example `timeout` exit `124` with parseable JSON output).
- Parser now accepts JSON numeric utilization keys (`busy`, `util`, `utilization`, `load`, `active`) even when `%` is omitted, plus nested `{"value": ...}` payloads.
- Runtime also probes DRM engine busy counters (`/sys/class/drm/card*/engine/*/busy`) and derives utilization from deltas, which keeps Intel GPU telemetry working when PMU/perf-counter access for `intel_gpu_top` is restricted.

Linux NPU integration details:

- Runtime now probes `intel_vpu` cumulative busy-time counters (`npu_busy_time` and `npu_busy_time_us`) from sysfs paths (for example `/sys/bus/pci/drivers/intel_vpu/*/npu_busy_time_us`) and computes utilization from consecutive deltas.
- This delta-based path is consulted before synthetic activity fallback, which helps avoid persistent `0%` chart values when direct `utilization` nodes are absent.

**UVR OpenVINO device note**: For vocal separation, generic preprocess targets like `ASR_PREPROCESS_DEVICE=NPU` are resolved against OpenVINO runtime-reported device IDs. GPU slot selection is passed directly in OpenVINO `device_type` (for example `GPU.0`, `GPU.1`). NPU slot selection uses OpenVINO `load_config` with `DEVICE_ID` while keeping provider `device_type=NPU`, because the ORT OpenVINO provider in this runtime rejects dotted NPU `device_type` values such as `NPU.0`. When `ASR_PREPROCESS_DEVICE=AUTO`, the runtime selects the next available Intel accelerator in OpenVINO discovery order and falls back to CPU if no Intel accelerator is available.

**OpenVINO compatibility note**: The runtime image pins OpenVINO 2026.5.1. The base image (`openvino/ubuntu24_runtime`) puts its own OpenVINO Python packages first on `PYTHONPATH`, so its tag and the `openvino`/`openvino-genai`/`openvino-tokenizers` pins in `pyproject.toml` must always move together; the Intel image build runs `scripts/docker/verify_openvino_versions.py` and fails if Python would import a different version than the one installed. Intel startup logs include ONNX Runtime/OpenVINO versions, provider paths, available devices, and Linux node visibility to distinguish device-mapping failures from provider compatibility failures. Hardware validation must confirm provider/device metadata identifies `GPU`; CPU fallback is not accepted as acceleration evidence.

**OpenVINO runtime env note**: The container exports `INTEL_OPENVINO_DIR=/opt/intel/openvino` and extends `LD_LIBRARY_PATH` with OpenVINO runtime library paths so `onnxruntime-openvino` can load provider dependencies in non-interactive startup paths. In hybrid images, the system OpenCL ICD loader remains ahead of CUDA's bundled OpenCL library so Intel GPU discovery can use `intel.icd`; CUDA libraries remain available later in the path. `LD_LIBRARY_PATH` is composed per build target inside the image and must **not** be restated in `docker-compose.yml`.

**Intel compose note**: `docker-compose.yml` exposes `LIBVA_DRIVER_NAME`, `ZE_AFFINITY_MASK`, and `OCL_ICD_VENDORS` as optional pass-through variables so the banner can show the exact container runtime environment when OpenVINO reports `devices=['CPU']`. Intel device passthrough lives in `compose/docker-compose.intel.yml` (or `compose/docker-compose.nvidia-intel.yml`), merged onto the base file.

**ONNX Runtime policy note**: The container uses deterministic ONNX runtime paths under `/app/libs/*` (`/app/libs/cpu`, `/app/libs/nvidia`, `/app/libs/intel`) instead of relying on ambiguous site-packages resolution. This avoids accidental CPU-only runtime selection on Intel preprocessing targets. Per-vendor images ship only their own runtime plus `/app/libs/cpu`; `modules/core/bootstrap.py` existence-checks every candidate, including explicit `ASR_DEVICE` selections, and degrades to the CPU runtime when the requested vendor library is absent.

## Local hardware validation

Every other test mocks the ASR engine, so a broken accelerator path still passes them.
**Always run the real-engine accuracy test when validating on a local machine:**

```bash
(
# 1. Bring up the stack for the target the audit recommended (BUILD_TARGET in .env):
#    cpu | intel | nvidia | nvidia-intel | full
# Same overlay resolution as the Method 2 build above. Intel targets add
# compose/docker-compose.intel-npu.yml when the host has an NPU. BUILD_TARGET is read without
# executing .env, exactly as there.
BUILD_TARGET="$(sed -n 's/^[[:space:]]*BUILD_TARGET[[:space:]]*=[[:space:]]*//p' .env | tail -n1 | tr -d '"'"'"'\r')"
case "$BUILD_TARGET" in
  cpu|intel|nvidia|nvidia-intel|full) ;;
  *) echo "BUILD_TARGET in .env is missing or unsupported: '$BUILD_TARGET'" >&2; exit 1 ;;
esac
OVERLAYS="-f compose/docker-compose.${BUILD_TARGET}.yml"
case "$BUILD_TARGET" in
  intel|nvidia-intel|full)
    [ -e /dev/accel ] && OVERLAYS="$OVERLAYS -f compose/docker-compose.intel-npu.yml" ;;
esac
docker compose -f docker-compose.yml $OVERLAYS up -d
)

# 2. Run the real-engine checks through the Docker test image, never on the host.
RUN_REAL_ASR=1 PIPELINE_STAGE=real-audio scripts/ci/build-and-test.sh          # smoke, <20 min
RUN_REAL_ASR=1 PIPELINE_STAGE=real-audio-stress scripts/ci/build-and-test.sh   # full matrix, ~2h
```

The override must match `BUILD_TARGET`; `compose/docker-compose.nvidia.yml` is an example, not a
default. `pytest` runs inside the test image because the real engine needs the per-vendor
ONNX Runtime under `/app/libs`, which a host interpreter does not have -- and because this
project runs every quality gate through `docker/Dockerfile.test` rather than on the host.

It posts `tests/e2e/fixtures/speech_known_text.wav` to the running service and asserts the
transcript contains both known sentences -- *"The quick brown fox jumps over the lazy
dog."* and *"Whisper Pro ASR is running a hardware acceleration test on this machine."* --
each in order and within one word of itself (the decoder is not deterministic on the
article of a sentence decoded in its own 3-second window; a missing or invented sentence
still fails), plus that segment timings span the full ~8.3s clip rather than stopping after the first
sentence.

The test is skipped unless `RUN_REAL_ASR=1`, so it never slows CI. It drives a live
container over HTTP (override with `WHISPER_BASE_URL`) because the real engine needs the
per-vendor ONNX Runtime under `/app/libs` and a provisioned `model_cache`, neither of which
exists in the test image. On a cold cache the request waits in the queue while the model
downloads; raise `REAL_ASR_TIMEOUT` if your connection is slow.

A passing transcript proves decoding works, **not** that the accelerator was used -- CPU
fallback also transcribes correctly. Pair it with `nvidia-smi --query-compute-apps` (CUDA)
or `intel_gpu_top` (Intel) as required above.

### Multilingual real-audio matrix

The single English fixture proves the engine decodes; it says nothing about the other
languages the service advertises. `tests/real_audio/` drives the same live service with
real neural speech in each language, plus degraded and malformed audio.

Run the **smoke set** by default -- a representative subset (4 languages across Latin,
Cyrillic and CJK, one code-switched clip, five degraded/malformed cases, and the request
contract checks) budgeted to finish in under 20 minutes:

```bash
RUN_REAL_ASR=1 PIPELINE_STAGE=real-audio scripts/ci/build-and-test.sh
```

The **full matrix** is opt-in stress testing. It takes about two hours, dominated by UVR
Vocal Separation preprocessing (~30-40s per request) rather than decoding, and adds the
20-minute long-form clip:

```bash
RUN_REAL_ASR=1 PIPELINE_STAGE=real-audio-stress scripts/ci/build-and-test.sh
```

The marker expressions those stages select (`real_audio and smoke`, and the whole matrix)
live in `tests/run_suite.sh`; the table further down maps each stage to its budget.

The rendered clips in `test_data/` stay out of the test image (`.dockerignore`); both
stages mount `test_data/` read-only from the checkout, so render them on the host first.
`scripts/generate_fixtures_docker.sh` renders inside the local `whisper-pro-asr-test`
image and never pulls it, so on a fresh checkout build that image first, then render, then
run the stage:

```bash
scripts/ci/build-and-test.sh                                # builds whisper-pro-asr-test
scripts/generate_fixtures_docker.sh                         # renders into test_data/
RUN_REAL_ASR=1 PIPELINE_STAGE=real-audio scripts/ci/build-and-test.sh
```

The committed core tier (`tests/e2e/fixtures/audio_matrix/core/*.flac`) needs no tooling.
To generate the rest -- the long tail, code-switched clips, adversarial audio and the
long-form stress clip -- install the fixture generator and run it once:

```bash
poetry install --with tools
python3 scripts/generate_audio_matrix.py all
```

Generation is idempotent and content-addressed; see
`tests/e2e/fixtures/audio_matrix/README.md`. `python3 scripts/generate_audio_matrix.py
verify` prints language coverage, including the languages Piper has no voice for.

Expectations are **data, not code**: each clip's manifest entry carries its tier, its
expected words, its acceptable detection codes and an optional `xfail_reason`. Tier A
asserts both transcript content and detected language; tier B (the long tail) asserts the
weaker "detected correctly, or at least transcribed to something". Tune a language by
editing `manifest.json`, never by editing a test.

| Variable | Default | Purpose |
| --- | --- | --- |
| `WHISPER_BASE_URL` | `http://127.0.0.1:9000` | Service under test |
| `REAL_ASR_TIMEOUT` | `900` | Per-request timeout (a cold cache downloads the model) |
| `REAL_ASR_ADVERSARIAL_TIMEOUT` | `120` | Tighter budget for malformed input; a timeout is a failure |
| `ASR_AUDIO_MATRIX_DIR` | `test_data/audio_matrix` | Generation cache and voice models |
| `RUN_GPU_LONG_ASR` | unset | Set to `1` to run the 20-minute long-form clip (NVIDIA only) |
| `LONG_ASR_MAX_RTF` | `1.0` | Wall-clock budget for the long-form clip, as a fraction of real time |

The long-form test additionally requires `nvidia-smi` on the host and is marked `slow`, so
it is excluded from the CI test stage by construction as well as by its skip guard.

Inside the Docker test image there are two stages, both opt-in and never part of `all`:

| Stage | Selection | Budget |
| --- | --- | --- |
| `PIPELINE_STAGE=real-audio` | `real_audio and smoke` | under 20 min |
| `PIPELINE_STAGE=real-audio-stress` | the whole matrix, then the long-form clip | ~2 h + 20 min |

Neither is referenced by `.github/workflows/ci.yml`. GitHub-hosted runners have no GPU, no
provisioned `model_cache` and no running service, so no real-engine test can execute there;
wiring the smoke stage into CI requires a self-hosted runner with the stack already up.

**Runtime model provisioning note**: Images no longer bake model weights. `modules/core/model_provisioning.py` downloads the models the active configuration needs at startup into `/app/model_cache`, reusing them when already present and valid. The container reports healthy immediately, and tasks submitted during the download wait in the scheduler queue with stage `Downloading Model (xx%)` rather than being rejected; `GET /status` reports `engines.whisper.status: "downloading"`. A failed download releases the queue gate so tasks surface a real engine error instead of waiting forever.

**Numba cache note**: The images set `NUMBA_CACHE_DIR=/tmp/numba-cache`, and `docker-compose.yml` moves it to `model_cache`, so libraries like `librosa` can write JIT caches, preventing `no locator available` cache failures during preprocessing.

**UVR accelerator fallback note**: When vocal separation explicitly targets Intel preprocessing (`ASR_PREPROCESS_DEVICE=NPU` or `GPU`) and OpenVINO cannot initialize the requested device, runtime retries other available Intel OpenVINO devices first, logs any ONNX Runtime CPU provider fallback, and then falls back to CPU preprocessing. `AUTO` may choose CPU immediately when OpenVINO reports no Intel accelerators.

**Dashboard hardware graph note**: The Hardware Acceleration chart now uses a hybrid distinction model for overlapping series with custom legend badges: explicit labels (`TYPE UNIT_ID - Name`) plus per-type line pattern and marker shape. Defaults are CUDA = solid/circle, Intel GPU = dashed/square, NPU = short-dashed/triangle. Marker spacing is also unit-specific so symbol cadence differs between series for easier visual separation.

Legacy telemetry fallback remains multi-unit aware: when `hardware_util` is missing, per-unit values are resolved by unit ID/index from legacy NVIDIA arrays and Intel GPU/NPU keyed/indexed telemetry fields.

## 3. Configuration & Device Selection

The service utilizes **Autonomous Hardware Sensing**, but the engine and the device are two
separate decisions.

**Engine.** The `intel` image sets `ASR_ENGINE=INTEL-WHISPER`; the others leave
it at `AUTO`. `ASR_ENGINE=AUTO` always resolves to **`FASTER-WHISPER`**, on every host. This
is deliberate: when the engine varied with the accelerator, the decoding behaviour -- and
therefore the transcript -- became a property of whichever machine a request landed on. One
engine everywhere makes a deployment reproducible across a fleet.

**Device.** The hardware still decides which *unit* runs the task, in this order:

1. **NVIDIA CUDA**
2. **AMD GPU** (detected and reported, but no HolyWhisper image drives it: on the `cpu` image everything runs on the CPU)
3. **Intel GPU (Arc/iGPU)**
4. **Intel NPU**
5. **CPU (Fallback)**

CTranslate2 has CUDA and CPU backends and nothing else. When the selected unit is one it
cannot drive -- Intel GPU, Intel NPU -- the ASR device is reported as **CPU** rather
than naming a device it cannot address, and that unit remains available for vocal
isolation, which runs on ONNX Runtime and does reach it.

An explicit `ASR_DEVICE` still constrains which tier is chosen.

**On Intel, the `intel` images already ask for the engine that can accelerate ASR. With another
image, or to override it:**

| Hardware | Engine to request |
| :--- | :--- |
| Intel Arc / iGPU | `ASR_ENGINE=INTEL-WHISPER` |
| Intel NPU | CPU fallback for ASR; use NPU for vocal isolation |
| AMD Radeon | Not supported for now: the `cpu` image |

**NVIDIA NeMo engine (opt-in).** `ASR_ENGINE=PARAKEET` (Parakeet-TDT-0.6B-v3) runs a NeMo
model through onnx-asr on the ONNX Runtime build
the image already carries -- no extra image target. It accelerates on CUDA and on an Intel
GPU (OpenVINO execution provider); NPU units run it on the CPU. The default model
covers 25 European languages (the optional `nemo-parakeet-tdt-0.6b-v2`, English only) and
cannot identify a language, so it loads a Whisper companion
(`ASR_MODEL`) that answers language detection and transcribes everything else; see the
`PARAKEET` entry in [REFERENCE.md](REFERENCE.md) and [ASR_ENGINE_EVALUATION.md](ASR_ENGINE_EVALUATION.md).

Device memory is the constraint to plan for. The NeMo model, its companion and -- with
`ENABLE_LD_PREPROCESSING` on -- a CUDA vocal-isolation worker share the card. On an 8 GB card
(RTX 3080 laptop) the three did not fit: set `NEMO_COMPANION_DEVICE=CPU` and
`NEMO_GPU_MEM_LIMIT_MB=3072`. Weights are downloaded on first start into
`model_cache/nemo/<model>` (Parakeet fp32 2.5 GB + int8 0.7 GB), at the revision pinned in
`modules/core/nemo_catalog.py`.

**Hybrid engines.** `HYBRID_ENGINES` is `false` by default. On a host carrying both a
CUDA/AMD GPU *and* an Intel GPU/NPU, setting it to `true` lets each unit run its native
engine in its own worker process, so both accelerators work at once. It is opt-in because
it reintroduces exactly the per-unit engine variation the single default engine removes.
It is ignored on single-vendor hosts, where it cannot apply.

If `ASR_ENGINE` is set explicitly to an unsupported value, startup fails fast with a clear validation error.

**Preprocessing Toggles:**

- `ENABLE_VOCAL_SEPARATION`: UVR/MDX-NET vocal isolation, on in the GPU images and off in `cpu`
  (each image sets it; a value you set wins). On clean test speech it buys nothing: measured on
  an RTX 5090 it gave no gain (0.9469 either way), cost 1.7 points on harder audio, and ran 76%
  slower (RTF 0.063 -> 0.110). It's on for the GPU images because films carry music and effects
  under the dialogue, where it has non-speech content to strip.

## Volume Mapping

Edit `docker-compose.yml`:

```yaml
volumes:
  - ./model_cache:/app/model_cache     # NPU compilation blobs and model weights (Critical for fast reload)
  - ./data:/app/data                   # Task history, telemetry, and system logs (upgrade-safe; backward-compatible)
  - /mnt/nas/movies:/movies            # Optional: same paths as Bazarr for zero-copy local_path/video_file
  - /mnt/nas/tv:/tv
```

> [!IMPORTANT]
> Media mounts (`/tv`, `/movies`) are an **optional optimisation**. Bazarr's real wire format
> always uploads raw PCM (`encode=false`); Whisper Pro materializes that upload under
> `WHISPER_TEMP_DIR` (compose ships `tmpfs: /tmp/whisper:size=2G,mode=1777`). Without media
> mounts the upload path must still work. If you deploy via Portainer or a custom compose
> and omit that tmpfs mount, `/tmp/whisper` can end up root-owned and unwritable. That alone
> does not guarantee failure: startup `_temp_dir()` falls back to a whisper-owned directory
> under `whisper-runtime`, and runtime `resolve_temp_dir` / `get_temp_dir` may further
> select `PERSISTENT_TEMP_DIR`. `No audio source provided` means materialization failed
> before a writable fallback accepted the upload (or the selected fallback itself could
> not accept it). Keep the tmpfs line (or any writable TEMP_DIR) so the preferred path
> stays on tmpfs.

## SSD Protection

If running on an SSD, consider adding a `tmpfs` mount to minimize write wear. See `docs/TUNING.md` for details.

## Read-only root filesystem

Optional. The container also runs with a read-only root filesystem, so nothing in it can change the
image's files. It then writes only to the mounted folders and the temp folder. In
`docker-compose.yml`, add one line to the service and keep the volumes and the `tmpfs` as they are:

```yaml
services:
  whisper-pro-asr:
    read_only: true
    tmpfs:
      - /tmp/whisper:size=2G,mode=1777
    volumes:
      - ./model_cache:/app/model_cache
      - ./data:/app/data
```

With `docker run`, add `--read-only`.

- `/tmp` can't be written then, so the libraries' temp files, and each upload over 1 MB while it
  arrives, go to a folder in `/app/data/tmp`. The next start removes it. Vocal isolation needs the
  most room there: see [Sizing Guidance](TUNING.md#sizing-guidance).
- With `PUID` set, the log says at startup that `/app/.cache` couldn't be given to that user. That's
  expected, and nothing is written there.
- To keep the libraries' temp files somewhere else, mount a folder or a tmpfs at `/tmp`.

## Verify

```bash
curl http://localhost:9000/health
```

It answers `{"status": "ok"}` once the service takes jobs. The first start downloads the models, and `docker logs -f whisper-pro-asr` shows it. On an Intel GPU, also [check that the GPU is used](#check-that-the-intel-gpu-is-used).

## Concurrency Verification (Required for Scheduler Changes)

When modifying scheduler, preemption, or model lifecycle code, run the scheduler tests before merge. Tests and linters run in the test image, which `scripts/ci/build-and-test.sh` builds, never on the host:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd):/app" -w /app whisper-pro-asr-test \
  python3 -m pytest -q --no-cov tests/inference/scheduler/
```

[CONCURRENCY.md](CONCURRENCY.md#validation-commands) has the end-to-end concurrency suite. Then run the complete suite with `scripts/ci/build-and-test.sh`.

The complexity gate alone:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd):/app" -w /app whisper-pro-asr-test \
  python3 -m radon cc -n B modules scripts holywhisper.py tests/check_coverage.py
```

It must print nothing. Any block it reports has complexity rank `B` or worse and fails the build. The other test files aren't part of this gate.

## Troubleshooting

- **NPU preprocessing unavailable**: Some NPU versions have memory limits for static shapes. Set `ASR_PREPROCESS_DEVICE=CPU` to bypass NPU preprocessing; Whisper ASR itself uses CPU unless an Intel GPU is selected with `INTEL-WHISPER`.
- **Models consuming too much RAM when idle**: Models are unloaded after 5 minutes without a task. Set `MODEL_IDLE_TIMEOUT` lower than its default 300, such as 60, to unload them sooner. A deferred cleanup timer starts after the last task completes and is cancelled when new tasks arrive, preventing unnecessary model reloads.
- **Out of memory or hangs during long movie transcription/vocal separation**: Ensure chunked processing is enabled. Check that `INTEL_ASR_CHUNK_DURATION` (default `300` seconds) and `UVR_CHUNK_DURATION` (default `600` seconds) are configured in your environment.
- **Optimization**: Check `docs/TUNING.md` for performance profiles.
