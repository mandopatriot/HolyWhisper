# Remote Hardware Validation

Every test in this repository except the real-audio suite mocks the ASR engine, so a
broken accelerator path passes them all. Proving a path therefore requires the hardware —
and no single machine has every accelerator. This document describes validating a build
target on a second machine over SSH.

See [`docs/SETUP.md`](SETUP.md) for the image table. A target counts as validated only
when its transcript matches the audio and a device-side reading taken while the work was
in flight shows the accelerator was used. A CPU fallback also produces a correct
transcript, so the first check alone never proves the accelerator.

## One command

```bash
scripts/remote_validate.sh <user>@<host>                     # preflight + hardware audit
scripts/remote_validate.sh <user>@<host> --device NPU --full # + build, run, accuracy suite
scripts/remote_validate.sh <user>@<host> --wsl Ubuntu --full --target full --compose nvidia --suite smoke
```

The script handles key creation, access checks, the hardware audit, sync, build, startup
and the test run. It stops with an exact command for the two steps that need your password
(authorising the key, and the `docker` group). Everything below explains what it does.

The third form is how the `full` image -- the one the unsuffixed `latest` tag is meant to
point at once a release repoints it -- is validated on a host that is not itself a full
one: `compose/docker-compose.full.yml` passes every vendor's devices
through, and Compose refuses to start a container whose listed device is missing, so on a
CUDA-only box (WSL2 has no `/dev/kfd`) the full *image* starts under the nvidia *override*.
`--compose` only changes which override file starts the stack; the image built is still
the target's.

## What you need

The remote's address, and a user name there that can run `docker` without sudo. On a new host, start
with the setup script from the table below. It makes the SSH key and checks Docker.

The scripts can't answer a password prompt. When the key isn't authorised on the remote yet, they
print what to run in your own terminal. `remote_validate.sh` stops with this command:

```bash
ssh-copy-id -i ~/.ssh/whisper_remote_validation.pub <user>@<host>
```

## Bootstrapping a host: which script to run

Two axes matter — the shell on the machine *driving* the validation (the operator), and the
OS of the machine *being* validated (the target). Every combination is covered:

| Target \ Operator shell | bash (Linux / macOS) | PowerShell (Windows) |
| :--- | :--- | :--- |
| **Linux** | `scripts/setup_linux_remote.sh <user>@<host>` | `scripts\setup_linux_remote.ps1 -RemoteHost <user>@<host>` |
| **macOS** | `scripts/setup_macos_remote.sh <user>@<host>` | `scripts\setup_macos_remote.ps1 -RemoteHost <user>@<host>` |
| **Windows** | `scripts/setup_windows_remote.sh <user>@<host>` | `bash scripts/setup_windows_remote.sh <user>@<host>` * |

\* There is no PowerShell port of the Windows bootstrapper, so run the shell script through
Git Bash or WSL (`bash scripts/setup_windows_remote.sh ...`) -- PowerShell cannot execute a
`.sh` directly. The command it prints, which the footnote below describes, is what runs on
the target and is unchanged.

The Windows bootstrapper's whole job is to emit one self-contained PowerShell command
to paste on the target. That command is plain text, so it can be produced from either
operator shell; only the target needs PowerShell, and
`scripts/setup_windows_remote.ps1` is what actually runs *there*.

The two PowerShell operator scripts for Linux and macOS dot-source
`scripts/remote_setup_common.ps1`, which holds the key generation, the BatchMode SSH
wrapper and the wait-for-host loop they share; keep either file thin and fix those in one
place.

Each bootstrapper generates the SSH key if absent, prints exactly one block to paste,
waits for the host to come up, verifies Docker is reachable, and finishes by printing the
`remote_validate.sh` command to run next. The only manual steps are the two that need the
remote user's own password — authorising the key, and (on Linux) joining the `docker`
group.

After bootstrapping, validation itself always runs through `scripts/remote_validate.sh`.

For repeated validation, `scripts/validation_matrix.sh` accepts a seventh `transport`
column: `linux` (default), `wsl`, or `wsl:<distro>`. Its first column identifies the
physical machine, so Linux and Windows dual-boot rows must share that label; the matrix
then serializes them instead of starting two conflicting GPU runs.

## Intel NPU: vocal isolation only

The NPU can't run the Whisper files this service uses. Its driver needs a fixed size for every model
input, and these files have inputs without one. The upstream project tested it on 2026-09-03 with
large-v3 on a Core Ultra 255H and a current driver. The model loads on the NPU in about four
seconds, and then every request fails with `ZE_RESULT_ERROR_UNKNOWN`. The same files work on the
GPU, and a plain OpenVINO pipeline without this service fails on the NPU in the same way.
HolyWhisper itself hasn't been tested on an NPU.

So with `ASR_DEVICE=NPU` and `INTEL-WHISPER`, the service reads the model's input sizes before it
starts (`device_probe.npu_can_execute()`). When they aren't fixed, transcription runs on the CPU,
and the log says so:

```text
ASR_DEVICE=NPU cannot execute this model: ...
ASR falls back to the CPU; the NPU stays available for UVR preprocessing.
```

It uses the CPU and not the Intel GPU on purpose. On a machine with both, the GPU has its own jobs,
and the NPU still does vocal isolation. `VERIFY_RUNTIME=false` skips the check, and then every
transcription on such a host fails.

Pass `--device NPU` only to find out whether a newer driver has changed this.

## Remote platforms: what each can actually validate

The container stack is Linux. Windows and macOS hosts run it inside a VM, and that VM's
accelerator passthrough — not the host's hardware — decides what can be proven.

| Remote OS | Reachable accelerators | Notes |
| :--- | :--- | :--- |
| **Linux** | NVIDIA, Intel GPU, Intel NPU | Full support; devices map directly |
| **Windows** (Docker Desktop / WSL2) | NVIDIA CUDA only | Intel GPU/NPU are **not** exposed to Linux containers — no `/dev/dri`, no `/dev/accel`. An AMD card isn't used: everything runs on the CPU |
| **macOS** (Docker Desktop) | none | The Linux VM has no GPU passthrough; Apple Silicon GPU and ANE are unreachable. Only the `cpu` target is meaningful |

Consequences worth stating before anyone spends a build on it:

- A **Windows** host is worth using for CUDA, and for confirming the images boot and fall
  back cleanly. It cannot validate Intel NPU or Intel GPU, whatever the machine contains —
  those need a Linux host.
- A **macOS** host validates the `cpu` target and nothing else. A green suite there says
  the software works; it says nothing about any accelerator.

### Shell differences

- **Linux / macOS** — SSH lands in a POSIX shell; commands run unchanged.
- **Windows** — SSH lands in PowerShell or `cmd`, where `uname`, `df` and the container
  invocations do not work. Run everything through WSL instead, either by SSHing directly
  into the WSL distro (simplest) or by wrapping each command:

  ```bash
  ssh -i ~/.ssh/whisper_remote_validation -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 <user>@<host> 'wsl -e bash -lc "<command>"'
  ```

  The same options as the audit command in step 1, and for the same reasons: the dedicated key
  because that is the only identity `remote_validate.sh` offers, and `BatchMode=yes` because
  a password prompt in an automated session hangs rather than failing.

  `scripts/remote_validate.sh --wsl` applies that wrapper automatically. Docker must be
  reachable *inside* WSL, which is the default with Docker Desktop's WSL2 integration
  enabled for that distro.

- **macOS** — `stat -c` does not exist (BSD `stat` uses `-f`), and there are no render
  nodes to read a GID from, so the Intel-specific steps are skipped entirely.

## Step 1: audit the remote, vendor-agnostically

Do not assume which accelerator the machine has — a host offered for its Intel NPU may
also carry an NVIDIA or AMD GPU, and the most valuable target may not be the one that
prompted the offer. The repo's auditor already detects every vendor and recommends a
`BUILD_TARGET`, and it can run on a host with nothing installed by piping it over:

```bash
ssh -i ~/.ssh/whisper_remote_validation -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 <user>@<host> 'bash -s -- --json' < scripts/audit_hardware.sh
```

It reports NVIDIA (plus whether the container toolkit works), AMD `/dev/kfd`, Intel render
nodes and their GID, Intel NPU `/dev/accel`, and free build space. Choose targets from
that output, not from what the owner mentioned.

## Step 2: confirm each present vendor can actually execute

Availability flags lie. Run only the checks for vendors the audit found.

**NVIDIA** — the toolkit must work inside a container, not just on the host:

```bash
# IMAGE must name the exact build under test -- the digest `docker images --digests` shows
# for it, or its commit-tagged form. `whisper-pro-asr:nvidia` is a moving tag: it is
# reassigned by every build, so probing it can report a pass for an image that is not the
# one you validated, which is the whole failure mode this document exists to prevent.
IMAGE='whisper-pro-asr@sha256:<digest of the build under test>'
ssh <user>@<host> "docker run --rm --gpus all $IMAGE python3 -c \"import ctranslate2;print('ct2 cuda devices:', ctranslate2.get_cuda_device_count())\""
```

**Intel GPU (OpenVINO)** — this lists the devices OpenVINO can open in the image and names
each GPU. A GPU in the list only shows the driver and render node work. A transcription that
`/status` reports as accelerated on the GPU is still the real check.

```bash
IMAGE='ghcr.io/mandopatriot/holywhisper@sha256:<digest of the build under test>'
# The render node is whatever the hardware audit reported. renderD128 is only the most
# common first one, so glob it and reuse the one path for the --device mapping and the GID.
RENDER_NODE="$(ssh <user>@<host> 'ls -1 /dev/dri/renderD* | head -n 1')"
ssh <user>@<host> "docker run --rm -i --device ${RENDER_NODE}:${RENDER_NODE} \
  --group-add \"\$(stat -c %g ${RENDER_NODE})\" --entrypoint python3 $IMAGE -" <<'EOF'
import openvino as ov
core = ov.Core()
print("OpenVINO devices:", core.available_devices)
for device in core.available_devices:
    if device.startswith("GPU"):
        print(device, core.get_property(device, "FULL_DEVICE_NAME"))
EOF
```

**Intel NPU** — presence of `/dev/accel` is not enough; OpenVINO enumeration is
authoritative (see the NPU section below).

## Requirements for driving it remotely

| Requirement | Why |
| :--- | :--- |
| Key-based SSH working non-interactively | A password prompt never returns in an automated session |
| Login user in the `docker` group | A `sudo` prompt cannot be answered non-interactively |
| 5–30 GB free, plus ~3 GB per model format | Targets range from `cpu` (~4.9 GB) to `full` (~29.8 GB) |

Verify the whole chain in one command:

```bash
ssh -i ~/.ssh/whisper_remote_validation -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 <user>@<host> 'id -nG | tr " " "\n" | grep -qx docker && echo ACCESS OK'
```

`BatchMode=yes` matters: it turns a would-be password prompt into an immediate error
rather than a hang.

## What the validation actually checks

1. **Provenance** — the image is built on the remote host from the current tree, or copied
   with its tag recorded. An image from another commit proves nothing about the change.
2. **What loaded** — read from the startup banner (`ASR Engine`, `Resource Pool`,
   `OpenVINO devices`, image edition), not from an HTTP 200. A successful response is
   entirely compatible with a silent CPU fallback.
3. **That the accelerator ran** — sampled *during* inference with `intel_gpu_top`
   or `nvidia-smi --query-compute-apps`. A correct transcript alone does not
   prove it; CPU fallback transcribes correctly too.
4. **Which process held the device** — engines run in isolated workers, so the device
   holder is normally a spawned child, not the API process.
5. **What each unit really did** — `/status` lists where transcription and vocal isolation ran on
   each unit. Only an entry with `measured: true` counts. The others are what the settings
   predict. `intel_gpu_top` doesn't show the NPU, so for the NPU this is the only evidence.
6. **That the tests ran** — a skipped test proves nothing. Report skipped tests and expected
   failures as such, not as passes.

Run a CUDA host again whenever torch moves to a new version. The image holds two copies of cuDNN,
one from apt and one that comes with torch, and only a run on a real card shows that they don't
match (`scripts/docker/install_cuda.sh`).

## Intel NPU

- Pass **both** `/dev/dri` and `/dev/accel`, plus the host render GID via `group_add`.
- Set `ASR_DEVICE=NPU` explicitly. `AUTO` ranks CUDA > GPU > NPU, so a machine with
  an iGPU will never select the NPU on its own.
- OpenVINO enumeration is authoritative: if the banner's `OpenVINO devices` lists no
  `NPU`, the device node alone does not make it usable and no NPU claim can be made.

## Comparing engines

`--suite bench` runs `tests/real_audio/test_engine_benchmark.py` with the engine that `--engine`
names. It measures the word error rate and speed per group of languages, translation and language
detection, and copies the report to `reports/engine_eval/<host>/` on this machine. The numbers in
[ASR_ENGINE_EVALUATION.md](ASR_ENGINE_EVALUATION.md) come from it.

With `--engine PARAKEET`, `[NeMo] route=nemo|whisper reason=...` in the service log says which of
its two models served a call. `cpu` as `asr_execution` in `/status` means Parakeet fell back to the
CPU, and a suite that passes doesn't show that.

## On a host that is in use

A validation run replaces the running container, because the container name and the image tag are
the same. The sync is `rsync --delete`, so it also replaces the files in the remote's work
directory, `~/whisper-pro-asr` by default. `.env` and `reports/` are never synced.

- `--work-dir PATH` uses another directory. It has to be a directory of its own. The script refuses
  `/`, the home directory and anything above it.
- `--no-build` starts the image that already has the target's tag, for a host without the 20 to
  35 GB an image build needs.

1. Write down what runs now: `docker inspect whisper-pro-asr` shows the image, the Compose directory
   and files, and the environment.
2. Pause Bazarr's Whisper provider.
3. Give the running image a second tag, such as `whisper-pro-asr:prod-backup-<date>`, and copy
   `.env` and the Compose files somewhere else.
4. Run with `--work-dir ~/whisper-pro-asr-eval`. A link there to the production `model_cache` saves
   downloading the models again.
5. Put the old tag and `.env` back, run `docker compose ... up -d --no-build` in the production
   directory, and check the engine in `/status`. Then resume Bazarr and search for one subtitle.

## Reporting

A remote result carries its provenance: host, image tag, source commit. "Decoding worked"
and "the accelerator was used" are reported separately, each with evidence. If the
hardware turns out not to support the path, that is the finding — not a run to repeat
until it looks green.

Send a transcript of the run through `scripts/scrub_validation_log.sh` before it goes into a commit
or an issue. It keeps the lines that are evidence and removes `user@host` and IPv4 addresses. A
host given by name alone stays in, so read the result first.

## What earlier runs found

Only a run on real hardware could show these.

- **An Intel device named for vocal isolation on an NVIDIA host** (RTX 3080 and Intel UHD Graphics,
  September 2026). With `ASR_PREPROCESS_DEVICE=GPU`, the service loaded the Intel ONNX Runtime, which
  has no CUDA support, and vocal isolation ran on the CPU at 0.48× real time while the log named the
  Intel GPU. CUDA did 2.40×. The service now loads the CUDA one when transcription uses CUDA
  (`bootstrap._intel_preprocess_is_reachable`). With default settings, the same laptop went from 0.90×
  to 8.34×.
- **Transcription on the CPU of the same laptop.** The scheduler took the unit that had been idle
  longest. Language detection had just used the NVIDIA card, so the transcription went to the Intel
  unit, where `FASTER-WHISPER` runs on the CPU. A three-minute clip took 13:35. The scheduler now
  prefers an idle unit the engine can use (`modules/inference/scheduler/unit_choice.py`), and the clip
  took 1:00. The startup banner said CUDA both times. The log line
  `Starting transcription on hardware unit <id>` and `/status` say where a job really runs.
- **Long audio on an Intel machine** (Core Ultra 255H, a 20-minute clip). `INTEL-WHISPER` on the GPU
  took about 8:40, with vocal isolation on the GPU or on the NPU. `FASTER-WHISPER` on the CPU was
  stopped at the client's 15-minute limit, and the tests reported that as failed checks. Raise
  `--timeout` for a CPU host.
- **Decoder settings don't fix long audio in several languages.** Five faster-whisper settings were
  tried on the 20-minute clip, and the worst repeat stayed at 11 or 12 times with each. Decoding by
  speech region fixed it. [docs/validation/v1.4.0](validation/v1.4.0/README.md) has those
  measurements.

The full notes, with the comparison of the Whisper engines that 2.1 removed, are in
[this page as of 2.0.1](https://github.com/mandopatriot/HolyWhisper/blob/v2.0.1/docs/REMOTE_VALIDATION.md).
The test plan for 1.4.0 and 1.5.0, `docs/RELEASE_VALIDATION_PLAN.md`, was removed in 2.1. Its rows and
results are [there too](https://github.com/mandopatriot/HolyWhisper/blob/v2.0.1/docs/RELEASE_VALIDATION_PLAN.md).
