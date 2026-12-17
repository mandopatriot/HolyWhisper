# Setup Guide

> **Network exposure:** with `-p 9000:9000` / `"9000:9000"` the service is reachable from other machines. In that case set **both** `API_KEY` (protects `/status`, `/history` and transcription) and `ADMIN_API_KEY` (protects settings, purge and log download, which otherwise rely only on an Origin/Referer check). Startup logs a warning for each one that is missing. Publish `127.0.0.1:9000:9000` to keep the service local. The bundled `docker-compose.yml` passes `API_KEY`, `ADMIN_API_KEY`, `SENTRY_ENABLED` (set `false` to opt out of crash reporting, which is on by default), `SENTRY_DSN` and `SENTRY_ENVIRONMENT` through from `.env` or the shell. If you use your own Compose file, list them under `environment:` too: a value in `.env` alone never reaches the container.

## Prerequisites

- Intel Core Ultra (Meteor Lake/Lunar Lake) with NPU, OR NVIDIA GPU (CUDA), OR generic CPU
- Windows 11 (WSL2) or Linux (Ubuntu 22.04+)
- Intel NPU drivers installed (for NPU acceleration)
- Docker

## Installation

### Method 1: Docker Hub (Recommended)

Create persistent host directories first, and make them writable by the container's runtime UID/GID up front, so task history, telemetry, and model downloads survive container restarts/updates. The image runs as the `nobody` user (UID/GID `65534:65534`) by default — both the CPU-only and Intel commands below run as `65534:65534` (the Intel one just sets `--user` explicitly to the same identity):

```bash
mkdir -p data model_cache
sudo chown -R 65534:65534 data model_cache
sudo chmod -R u+rwX data model_cache
```

(`sudo` is required since your own user normally doesn't own files as UID 65534. The explicit `chmod` guarantees write access for that UID even if the directories pre-existed with restrictive permissions -- ownership alone doesn't grant write access if the owner-write bit was already cleared.)

The commands below publish port 9000 on every interface, so they pass both keys from your shell, and refuse to start if either is unset. Set them first, for example:

```bash
API_KEY="$(openssl rand -hex 24)" && ADMIN_API_KEY="$(openssl rand -hex 24)" && export API_KEY ADMIN_API_KEY
```

If `openssl` fails, nothing is exported and the `docker run` below stops with "API_KEY: set it first" instead of starting without keys. To keep the service local instead, publish `127.0.0.1:9000:9000` and leave out the two `-e` options.

CPU-only (works on any host; the service auto-detects hardware and falls back to CPU when no accelerator device is mapped):

```bash
docker run -d --name whisper-pro-asr -p 9000:9000 \
  -e API_KEY="${API_KEY:?set it first}" -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --tmpfs /tmp/whisper:size=2G --tmpfs /tmp/numba-cache:size=128M \
  -v "$(pwd)/data:/app/data" -v "$(pwd)/model_cache:/app/model_cache" \
  ventura8/whisper-pro-asr
```

If the container still reports permission errors writing to `data`/`model_cache` (e.g. you skipped the setup step above), re-run `sudo chown -R 65534:65534 data model_cache && sudo chmod -R u+rwX data model_cache`. `docker compose` (Method 2 below) automates this via its `init-permissions` service.

Intel iGPU/Arc hosts (GPU-only, no NPU) — only if `/dev/dri` and at least one `/dev/dri/renderD*` render node exist on the host (skip this variant, use the CPU-only command above, on NVIDIA/AMD/CPU-only systems; without a renderD* node the `--group-add` derivation below resolves to an empty string and the command fails):

```bash
docker run -d --name whisper-pro-asr -p 9000:9000 --device /dev/dri --user 65534:65534 \
  -e API_KEY="${API_KEY:?set it first}" -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --group-add "$(stat -c '%g' /dev/dri/renderD* 2>/dev/null | head -n 1)" \
  --tmpfs /tmp/whisper:size=2G --tmpfs /tmp/numba-cache:size=128M \
  -v "$(pwd)/data:/app/data" -v "$(pwd)/model_cache:/app/model_cache" \
  ventura8/whisper-pro-asr
```

Intel NPU hosts — only if `/dev/dri`, `/dev/accel`, and at least one `/dev/dri/renderD*` render node exist on the host:

```bash
docker run -d --name whisper-pro-asr -p 9000:9000 --device /dev/accel --device /dev/dri --user 65534:65534 \
  -e API_KEY="${API_KEY:?set it first}" -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --group-add "$(stat -c '%g' /dev/dri/renderD* 2>/dev/null | head -n 1)" \
  --tmpfs /tmp/whisper:size=2G --tmpfs /tmp/numba-cache:size=128M \
  -v "$(pwd)/data:/app/data" -v "$(pwd)/model_cache:/app/model_cache" \
  ventura8/whisper-pro-asr
```

The two Intel commands above explicitly set `--user 65534:65534`; the CPU-only command relies on the image's built-in default user (also `65534:65534`, the `nobody` identity). In all cases the `data`/`model_cache` ownership from the setup step above already covers the required write access.

### Method 2: Local Build

```bash
git clone https://github.com/ventura8/Whisper-Pro-ASR.git
cd Whisper-Pro-ASR

# 1. Audit the host, then pick the hardware target and record it in .env
scripts/audit_hardware.sh --env            # Linux; or scripts/audit_hardware.ps1 -Env on Windows/WSL2

# (or set it by hand -- run this INSTEAD of the audit, not after it. .env is read
#  top-to-bottom with the last assignment winning, so appending a second BUILD_TARGET
#  line silently overrides whatever the audit just detected:)
echo "BUILD_TARGET=nvidia" >> .env          # cpu | intel | intel-xpu | nvidia | nvidia-whisperx | full | nvidia-intel

# 2. For Intel (or nvidia-intel) also pin the host render group. `--env` above already
#    wrote it; do this by hand only if you set BUILD_TARGET yourself. renderD128 is not
#    guaranteed to exist -- the first render node is renderD128 on most hosts but numbering
#    starts higher when other DRM devices are present -- so glob rather than hardcode:
echo "HOST_INTEL_RENDER_GID=$(stat -c '%g' /dev/dri/renderD* | head -n 1)" >> .env

# 3. Resolve BUILD_TARGET to its overlay files. Most targets are one file, but two are not:
#    intel-xpu declares no devices of its own and REQUIRES docker-compose.intel.yml as its
#    parent (on its own it starts with no render-group membership, so the XPU torch build
#    finds no device and openai-whisper silently runs on the CPU), and any Intel target
#    additionally needs docker-compose.intel-npu.yml when NPU preprocessing is wanted --
#    `devices:` is mandatory in Compose, so /dev/accel cannot be listed unconditionally.
#    There is no default here: docker-compose.nvidia.yml on an Intel, AMD or CPU host
#    either fails on a device that does not exist or starts an image with no passthrough.
# Read only BUILD_TARGET, without executing .env. `. ./.env` runs the whole file as
# shell and exports every variable in it; the one value needed here is the target the
# override filename interpolates. Compose still reads .env itself for the container.
BUILD_TARGET="$(sed -n 's/^[[:space:]]*BUILD_TARGET[[:space:]]*=[[:space:]]*//p' .env | tail -n1 | tr -d '\"'\''\r')"
case "$BUILD_TARGET" in
  cpu|intel|intel-xpu|nvidia|nvidia-intel|nvidia-whisperx|full) ;;
  *) echo "BUILD_TARGET in .env is missing or unsupported: '$BUILD_TARGET'" >&2; exit 1 ;;
esac
case "$BUILD_TARGET" in
  intel-xpu) OVERLAYS="-f docker-compose.intel.yml -f docker-compose.intel-xpu.yml" ;;
  *)         OVERLAYS="-f docker-compose.${BUILD_TARGET}.yml" ;;
esac
# Add the NPU passthrough only on an Intel-bearing target whose host actually has one.
case "$BUILD_TARGET" in
  intel*|nvidia-intel|full)
    [ -e /dev/accel ] && OVERLAYS="$OVERLAYS -f docker-compose.intel-npu.yml" ;;
esac
docker compose -f docker-compose.yml $OVERLAYS up -d --build
```

`docker-compose.yml` passes only the variables it lists into the container; a variable set in `.env` or on the command line but not listed there has no effect. The subtitle layout (`SUBTITLE_DEFAULT_LAYOUT`, `SUBTITLE_MAX_LINE_WIDTH`, `SUBTITLE_MAX_LINES`, `SUBTITLE_LAYOUT_WORDS`) and the hallucination filters (`HALLUCINATION_REPETITION_THRESHOLD`, `SPEECH_CHECK`) are listed with their defaults.

The audit verifies NVIDIA availability with both `nvidia-smi` and a real Docker GPU
probe. This is authoritative even when a Docker daemon configuration file does not list
an `nvidia` runtime explicitly.

Device passthrough differs per vendor, so it lives in a per-target override file rather
than the base compose. Merge the one matching `BUILD_TARGET`:

Sizes are uncompressed on-disk (`docker images`); a registry reports a smaller
compressed number.

| Target | Override file | Size |
| :--- | :--- | ---: |
| `cpu` | `docker-compose.cpu.yml` | ~4.9 GB |
| `intel` | `docker-compose.intel.yml` | ~5.2 GB |
| `nvidia` | `docker-compose.nvidia.yml` | ~17.5 GB |
| `nvidia-intel` | `docker-compose.nvidia-intel.yml` | ~17.9 GB |
| `nvidia-whisperx` | `docker-compose.nvidia-whisperx.yml` | ~18.4 GB (adds speaker diarization) |
| `full` | `docker-compose.full.yml` | NVIDIA + Intel ONNX Runtime + WhisperX; preferred for diarization |
| `intel-xpu` | `docker-compose.intel-xpu.yml` | ~11.2 GB (adds openai-whisper on the Intel GPU) |
| AMD GPUs | — | Not supported for now: use `cpu`. |

The `Dockerfile` also supports direct target builds. Intel-bearing targets use the
pinned OpenVINO runtime base; their Compose overrides set it explicitly because the
base Compose file defaults CPU builds to Ubuntu. Pass the Ubuntu base explicitly for
`cpu` and `nvidia` (the matching Compose overrides already do this):

```bash
docker buildx build --load --target intel -t whisper-pro-asr:intel .
docker buildx build --load --target cpu \
  --build-arg RUNTIME_BASE=ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517 \
  -t whisper-pro-asr:cpu .
```

Production targets remove build-only bytecode caches and static archives in the same
Docker layer that creates them. Verify a completed image with
`scripts/docker/verify_no_build_artifacts.sh` through `docker run`.
Each production target performs a final post-copy purge, so shipped images contain no
Python bytecode caches or static link archives from shared/vendor runtime layers.

CUDA targets intentionally retain Torch's complete CUDA dependency set, including NCCL,
cuSPARSELt, and NVSHMEM, because UVR loads those libraries dynamically, including in
single-GPU deployments.

Using the base file alone starts the container with **no accelerator passthrough**. WSL2
hosts additionally merge `docker-compose.wsl.yml`.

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

This controls the container timezone (`TZ`) without editing compose YAML. The default compose runtime keeps a non-root identity example in `docker-compose.yml`; Linux Intel hosts should also set `HOST_INTEL_RENDER_GID` in `.env` (derive via `stat -c '%g' /dev/dri/renderD128`, or `stat -c '%g' /dev/dri/renderD* | head -n 1` if multiple render nodes exist) so `group_add: ["${HOST_INTEL_RENDER_GID:?...}"]` matches their host's actual render group when their render/accel nodes require it — there is no silent numeric default.

Before starting, ensure local bind-mount directories exist:

```bash
mkdir -p data model_cache
```

**Automatic permission fix**: The `init-permissions` service in `docker-compose.yml` runs once on every `docker compose up`, fixing bind-mount ownership so the runtime user can write task history and model cache. This ensures history persists across image updates and stack redeployments without any manual intervention.

For local quality runs, `Dockerfile.test` uses BuildKit cache mounts for `apt`, `pip`, `poetry`, `npm`, and Playwright browser downloads to speed repeated builds. Keep Docker BuildKit enabled.

**Note**: The system automatically detects NVIDIA CUDA, Intel GPU, and Intel NPU resources. Manual device selection (`ASR_DEVICE`) is optional; Intel NPUs accelerate vocal isolation rather than Whisper ASR.

**NVIDIA CUDA compose note**: Uncomment the NVIDIA reservation block in `docker-compose.yml` when deploying on CUDA hosts, then launch normally:

```bash
docker compose up -d --build --force-recreate
```

Set `NVIDIA_VISIBLE_DEVICES` in `.env` if you need to target specific GPUs (for example `NVIDIA_VISIBLE_DEVICES=0`).

**Intel Docker access note**: Intel GPU/NPU inference requires device nodes inside the container. The shipped `docker-compose.yml` now documents separate Linux and Windows/WSL2 Intel snippets:

- Linux Intel hosts: uncomment `group_add: ["${HOST_INTEL_RENDER_GID:?...}"]` (set `HOST_INTEL_RENDER_GID` in `.env` via `stat -c '%g' /dev/dri/renderD* | head -n 1`; no silent default) plus `/dev/dri:/dev/dri` and `/dev/accel:/dev/accel`.
- Windows 11 / WSL2 Intel hosts: uncomment `/dev/dxg:/dev/dxg`, and also `/dev/dri:/dev/dri` and `/dev/accel:/dev/accel` when WSL exposes them.

**Intel telemetry container-access note (Ubuntu 24.04)**: Hardware telemetry tools need additional low-level visibility beyond device-node passthrough.

- `intel_gpu_top` requires Intel DRM access plus performance-counter capability (`PERFMON` preferred; `SYS_ADMIN` fallback for older runtimes).
- The Windows/WSL2 Intel snippet in `docker-compose.yml` also documents `pid: host`, `privileged: true`, and relaxed seccomp/capability settings to improve PMU/sysfs compatibility when telemetry or OpenVINO enumeration is blocked by container isolation.
- NPU busy-time telemetry requires read-only sysfs visibility so `npu_busy_time` or `npu_busy_time_us` counters are visible from inside the container.
- No extra host package installs are required. Intel telemetry CLI tooling is bundled automatically in the container image, with runtime fallback to sysfs-delta probing when optional tools are unavailable.

**Intel launch note**: After uncommenting the relevant Intel block in `docker-compose.yml`, launch normally:

```bash
docker compose up -d --build --force-recreate
```

For Linux Intel hosts, prefer `/dev/dri:/dev/dri` and `/dev/accel:/dev/accel` directory mappings instead of a single `/dev/accel/accel0` node so multi-GPU and multi-NPU systems stay visible to runtime discovery.

Equivalent direct `docker run` telemetry flags:

```bash
docker run -d \
  --device /dev/dri:/dev/dri \
  --device /dev/accel:/dev/accel \
  --pid=host \
  --privileged \
  --cap-add=PERFMON \
  --cap-add=SYS_ADMIN \
  -v /sys:/sys:ro \
  -v /sys/class/accel:/sys/class/accel:ro \
  -v /sys/bus/pci/drivers/intel_vpu:/sys/bus/pci/drivers/intel_vpu:ro \
  ventura8/whisper-pro-asr
```

**Production persistence note**: The runtime writes history/telemetry to `/app/data` by default. Keep `./data:/app/data` mounted so tasks survive restarts and image updates. The `init-permissions` init container guarantees the directory is writable by the configured UID/GID on every deployment.

**History compatibility note**: Default mapping remains `./data:/app/data`. If a prior setup wrote history into `./data`, runtime can import from legacy candidates automatically; you can also set `WHISPER_LEGACY_STATE_DIR` explicitly if needed.

**Intel detection note**: The runtime treats OpenVINO device enumeration as authoritative for runnable Intel GPU/NPU scheduler units. Linux nodes (`/dev/accel/accel0`, `/dev/dri`) are still reported in startup diagnostics, but node visibility alone no longer registers Intel units for scheduling; OpenVINO must report `NPU`/`GPU` inside the container.

**Intel diagnostics note**: Startup logs now include deeper Intel probes to pinpoint why OpenVINO may still report `devices=['CPU']`:

- `OpenVINO target probe`: direct `FULL_DEVICE_NAME` probes for `GPU`, `GPU.0`, `NPU`, `NPU.0` with per-target errors.
- `Intel process security`: `uid/gid/groups`, effective Linux capabilities (`CapEff`), and seccomp mode.
- `Intel runtime env`: key variables (`INTEL_OPENVINO_DIR`, `LD_LIBRARY_PATH`, `LIBVA_DRIVER_NAME`, `ONEAPI_DEVICE_SELECTOR`, `ZE_AFFINITY_MASK`, `OCL_ICD_VENDORS`).
- `Intel node details`: mode/uid/gid for `/dev/accel/*` and `/dev/dri/renderD*`.
- `Intel sysfs`: vendor/device/driver mapping from `/sys/class/drm/renderD*/device` and `/sys/class/accel/accel*/device`.

Deep OpenVINO target probing (`GPU/GPU.0/NPU/NPU.0`) is **disabled by default** to avoid crash loops on some driver/plugin combinations. Enable only when explicitly troubleshooting:

```bash
INTEL_DEEP_OV_PROBE=true docker compose up -d --build --force-recreate
```

If nodes are visible but `OpenVINO target probe` reports GPU/NPU unavailable, the blocker is usually host kernel driver exposure or container security policy rather than ONNX provider injection.

## AMD GPUs

HolyWhisper ships no AMD (ROCm) image for now: no AMD host has been available to validate
one. On an AMD host, run the `cpu` image. The service still detects an AMD GPU and reports it
on the status page, but nothing runs on it.

## 3. Configuration & Device Selection

The service utilizes **Autonomous Hardware Sensing**, but the engine and the device are two
separate decisions.

**Engine.** `ASR_ENGINE=AUTO` always resolves to **`FASTER-WHISPER`**, on every host. This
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

**To accelerate ASR on Intel, ask for the engine that can:**

| Hardware | Engine to request |
| :--- | :--- |
| Intel Arc / iGPU | `ASR_ENGINE=INTEL-WHISPER` |
| Intel NPU | CPU fallback for ASR; use NPU for vocal isolation |
| AMD Radeon | Not supported for now: the `cpu` image |

**NVIDIA NeMo engines (opt-in).** `ASR_ENGINE=PARAKEET` (Parakeet-TDT-0.6B-v3) or
`ASR_ENGINE=CANARY` (Canary-1B-v2) run NeMo models through onnx-asr on the ONNX Runtime build
the image already carries -- no extra image target. They accelerate on CUDA and on an Intel
GPU (OpenVINO execution provider); NPU units run them on the CPU. The default models
cover 25 European languages (the optional `nemo-parakeet-tdt-0.6b-v2`, English only) and
cannot identify a language, so each loads a Whisper companion
(`ASR_MODEL`) that answers language detection and transcribes everything else; see the
routing table in the README and [ASR_ENGINE_EVALUATION.md](ASR_ENGINE_EVALUATION.md).

Device memory is the constraint to plan for. The NeMo model, its companion and -- with
`ENABLE_LD_PREPROCESSING` on -- a CUDA vocal-isolation worker share the card. On an 8 GB card
(RTX 3080 laptop) the three did not fit: set `NEMO_COMPANION_DEVICE=CPU` and
`NEMO_GPU_MEM_LIMIT_MB=3072`. Canary-1B-v2 alone needs ~6.6 GB at fp32 and wants a 12 GB+
card. Weights are downloaded on first start into `model_cache/nemo/<model>` (Parakeet
fp32 2.5 GB + int8 0.7 GB; Canary 4 GB + 1 GB), at the revision pinned in
`modules/core/nemo_catalog.py`.

**Hybrid engines.** `HYBRID_ENGINES` is `false` by default. On a host carrying both a
CUDA/AMD GPU *and* an Intel GPU/NPU, setting it to `true` lets each unit run its native
engine in its own worker process, so both accelerators work at once. It is opt-in because
it reintroduces exactly the per-unit engine variation the single default engine removes.
It is ignored on single-vendor hosts, where it cannot apply.

If `ASR_ENGINE` is set explicitly to an unsupported value, startup fails fast with a clear validation error.

**Preprocessing Toggles:**

- `ENABLE_VOCAL_SEPARATION=false` (default): UVR/MDX-NET vocal isolation is off. Measured on
  an RTX 5090 it gave no gain on clean speech (0.9469 either way), cost 1.7 points on harder
  audio, and ran 76% slower (RTF 0.063 -> 0.110). Its one win was hallucinated quiet windows
  (12 -> 10 of 25), and WHISPERX scores 0/25 there while being faster. Turn it on for
  music-heavy source material, where there is genuinely non-speech content to strip.

## Speaker Diarization Setup

To enable speaker diarization (identifying who said what), you need a **Hugging Face token** with access to PyAnnote speaker segmentation models:

1. Create a free account at [huggingface.co](https://huggingface.co)
2. Accept the license terms for [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
3. Generate an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
4. Set the diarization token environment variable in your `docker-compose.yml` (`DIARIZATION_HF_TOKEN`):

```yaml
environment:
  - DIARIZATION_HF_TOKEN=hf_your_token_here
```

> [!IMPORTANT]
> **Without `DIARIZATION_HF_TOKEN`**, diarization requests will fall back to standard transcription (without speaker labels). The token is only required if you use `diarize=true` in API calls.

## Volume Mapping

Edit `docker-compose.yml`:

```yaml
volumes:
  - ./model_cache:/app/model_cache     # NPU compilation blobs + diarization models (Critical for fast reload)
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

## Model cache tip

The `model_cache` volume now also stores cached WhisperX alignment and PyAnnote diarization models. Mapping this volume avoids re-downloading these models on container restarts.

## SSD Protection

If running on an SSD, consider adding a `tmpfs` mount to minimize write wear. See `docs/TUNING.md` for details.

## Verify

```bash
docker compose logs -f
# Look for: "Model loaded successfully!"
```

## Watch JS E2E In A Real Browser

Use the headed Playwright helpers to see test steps live in Chromium.

Linux/macOS (sh):

```bash
scripts/quality/run-e2e-headed.sh
```

Windows (PowerShell):

```powershell
./scripts/quality/run-e2e-headed.ps1
```

Run a single spec (both scripts accept extra Playwright args):

```bash
scripts/quality/run-e2e-headed.sh tests/e2e/dashboard-filters.spec.cjs
```

```powershell
./scripts/quality/run-e2e-headed.ps1 -- tests/e2e/dashboard-filters.spec.cjs
```

Optional slow-motion override:

```bash
PW_SLOW_MO=300 scripts/quality/run-e2e-headed.sh
```

```powershell
./scripts/quality/run-e2e-headed.ps1 -SlowMoMs 300
```

## Concurrency Verification (Required for Scheduler Changes)

When modifying scheduler, preemption, or model lifecycle code, run concurrency-focused tests before merge:

```bash
pytest -q tests/inference/scheduler/test_scheduler.py tests/inference/scheduler/test_concurrency_coverage_edges.py tests/inference/scheduler/priority/*
```

Then run the complete suite in your normal CI/local workflow.

For local parity with CI complexity gates, run:

```bash
python3 -m radon cc -n B modules whisper_pro_asr.py
```

This command must produce no output. Any reported block means complexity rank `B` or worse and is a build failure condition.

## Troubleshooting

- **NPU preprocessing unavailable**: Some NPU versions have memory limits for static shapes. Set `ASR_PREPROCESS_DEVICE=CPU` to bypass NPU preprocessing; Whisper ASR itself uses CPU unless an Intel GPU is selected with `INTEL-WHISPER`.
- **Diarization not working**: Ensure `DIARIZATION_HF_TOKEN` is set and you have accepted the PyAnnote model license on Hugging Face.
- **Models consuming too much RAM when idle**: Set `MODEL_IDLE_TIMEOUT=300` to automatically unload models after 5 minutes of inactivity. A deferred cleanup timer starts after the last task completes and is cancelled when new tasks arrive, preventing unnecessary model reloads.
- **Out of memory or hangs during long movie transcription/vocal separation**: Ensure chunked processing is enabled. Check that `INTEL_ASR_CHUNK_DURATION` (default `300` seconds) and `UVR_CHUNK_DURATION` (default `600` seconds) are configured in your environment.
- **Optimization**: Check `docs/TUNING.md` for performance profiles.

The Docker Radon gate targets production Python and coverage tooling; test
orchestration remains enforced by the dedicated test, lint, and security stages.
