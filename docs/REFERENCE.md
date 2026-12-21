# Reference

The full reference from the original Whisper Pro ASR README: features, configuration, the complete `docker-compose.yml`, the API, Bazarr setup and project structure. For a short start, see the [README](../README.md).

Engineered for seamless integration with **Bazarr** and the broader media automation stack, it offloads computationally intensive AI tasks from your primary system resources, providing industrial-strength transcription with speaker identification and rapid hardware context switching.

## Concurrency-First Priority

Concurrency correctness is the top project priority.

- Any change that can affect scheduling, locks, queues, events, or model lifecycle must preserve deadlock and livelock safety before feature throughput optimizations.
- Priority/preemption synchronization waits are intentionally unbounded (waiting indefinitely with periodic logging every 30 seconds to survive heavy load); requests must wait until hardware and preemption handoff are available instead of failing on scheduler timeouts.
- Concurrency-affecting changes require matching liveness regression tests and documentation updates in this repository.
- Guarantee model: practical high-confidence liveness with explicit assumptions and CI stress evidence, not absolute universal proof across all OS and third-party internals.

---

## ⚡ Quick Start

Deploy instantly using standard `docker-compose.yml`:

```yaml
services:
  whisper-pro-asr:
    # Choose the edition matching your hardware (the README's Hardware table) and uncomment
    # its devices below; latest is `full`. Models are downloaded on first start into
    # ./model_cache, so images ship without weights:
    #   cpu | intel | intel-xpu | nvidia | nvidia-whisperx | full
    #   nvidia-intel      (see the image table below)
    image: ghcr.io/mandopatriot/holywhisper:latest
    container_name: whisper-pro-asr
    ports:
      # Reachable from other machines? Set BOTH API_KEY (status, transcription) and
      # ADMIN_API_KEY (history, settings, logs, purge). Use "127.0.0.1:9000:9000" to keep it local.
      - "9000:9000"
    restart: unless-stopped

    # 1. Intel Silicon (NPU/GPU)
    # Linux Intel hosts (the entrypoint adds the nodes' groups itself):
    # devices:
    #   - /dev/dri:/dev/dri # Intel iGPU / Arc (all render nodes)
    #   - /dev/accel:/dev/accel # Intel NPU (all accel nodes)
    # Windows 11 / WSL2 Intel hosts:
    # devices:
    #   - /dev/dxg:/dev/dxg # WSL GPU bridge
    #   - /dev/dri:/dev/dri # Optional if WSL exposes DRM render nodes
    #   - /dev/accel:/dev/accel # Optional if WSL exposes Intel NPU accel nodes
    # pid: host
    # privileged: true

    # 2. NVIDIA Silicon (CUDA)
    # Note: Requires NVIDIA Container Toolkit on the HOST for driver passthrough.
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           count: 1
    #           capabilities: [ gpu ]

    environment:
      # Runs as you (id -u, id -g): the container gives ./model_cache and ./data to that user
      # and drops root before Python starts. Set USER_ID and GROUP_ID in .env.
      - PUID=${USER_ID:?set USER_ID in .env}
      - PGID=${GROUP_ID:?set GROUP_ID in .env}
      # --- [AUTHENTICATION] --- set both in .env when the port is reachable from other machines
      - API_KEY=${API_KEY:-}
      - WHISPER_API_KEY=${WHISPER_API_KEY:-}  # older name for API_KEY, used when API_KEY is empty
      - ADMIN_API_KEY=${ADMIN_API_KEY:-}
      # --- [SSD WRITE PROTECTION] ---
      - WHISPER_TEMP_DIR=/tmp/whisper

    tmpfs:
      - /tmp/whisper:size=2G,mode=1777

    volumes:
      # AI models are downloaded here on first start and reused on every restart.
      # Also holds pre-compiled hardware binaries (NPU) and the Hugging Face cache.
      - ./model_cache:/app/model_cache
      # Persistent storage for task history, telemetry, and system logs
      - ./data:/app/data
      # Recommended: Map your media volumes to enable instant (0-copy) local processing
      # The service will prioritize reading these files directly over network uploads.
      - /path/to/my/media:/media
      - /mnt/nas/tv:/tv
      - /mnt/nas/movies:/movies
```

1. Save the configuration.
2. Launch: `docker compose up -d`

> [!TIP]
> **Not sure which edition to pick?** Run `scripts/audit_hardware.sh` (Linux) or
> `scripts/audit_hardware.ps1` (Windows / Docker Desktop on WSL2). It inspects the host's
> GPUs, real Docker NVIDIA access, render nodes, Intel NPU and AMD ROCm nodes, and free disk,
> then prints the recommended `BUILD_TARGET` and `docker compose` command. Add `--env`
> (`-Env` in PowerShell) to write `BUILD_TARGET`/`HOST_INTEL_RENDER_GID` straight into `.env`.
>
> **Autonomous Hardware Resolution**: The engine automatically detects and adapts to your specific hardware (NVIDIA CUDA, Intel NPU, or Integrated GPU), optimizing the processing pipeline without requiring manual intervention. On WSL2 `/dev/dxg`, AMD detection still works, but UVR falls back to CPU in this Linux container.

## First Start

Images ship **without model weights**. On first start the service downloads the models it
needs into `./model_cache` and reuses them on every subsequent start.

- The container reports **healthy** immediately and the API stays reachable while the
  download runs -- it does not block startup.
- Transcription requests submitted during the download are **held in the queue** with the
  stage `Downloading Model (xx%)`, then run automatically once it completes. They are not
  rejected.
- `GET /status` reports `engines.whisper.status: "downloading"` while this is happening.
- Expect roughly 3-4.5 GB on first start, depending on the target and whether vocal
  separation is enabled. Later starts skip straight to serving.

Keep `./model_cache` on a persistent volume; deleting it forces a fresh download.

## Static Analysis

SonarQube Cloud analyses every pull request and `main`, and both publish jobs depend on its quality gate, so a failed gate stops a release. In a repository without a `SONAR_TOKEN` secret (a fork, or a copy with no SonarCloud project) the analysis is skipped, and so are the publish jobs that depend on it. A release tag is not scanned itself (tag analysis is unavailable on this plan); its run requires `main`'s analysis of the same commit to have passed the gate, so tag only commits already on `main`. `sonar-project.properties` holds the configuration and is shared with the local scanner, so a scan run before pushing applies the same rules to the same files:

```bash
read -rsp 'SonarQube token: ' SONAR_TOKEN && export SONAR_TOKEN && echo
scripts/sonar_scan_local.sh                  # findings only
scripts/sonar_scan_local.sh --with-coverage  # runs the test stages first
```

Coverage measures `modules/`, `holywhisper.py` and `scripts/`. The last was omitted from `pyproject.toml's [tool.coverage]` until v1.4.1 — the fixture generator, audio catalog and model preloader were unmeasured, and three security fixes landed there untested as a result.

## Frontend Quality Gates

Dashboard UI quality is validated with ESLint, Stylelint, Vitest coverage gates, and mandatory Playwright E2E tests. All of these run exclusively inside the Docker test image via the repository's Docker quality wrapper — never directly on the host:

```bash
scripts/ci/build-and-test.sh
```

```powershell
./scripts/ci/build-and-test.ps1
```

These build `docker/Dockerfile.test` and run `tests/run_suite.sh` inside it, which executes each step of the frontend gate list individually (HTML/JS/JS-complexity/CSS/TOML lint, `npm audit --audit-level=low`, Vitest, fixture-mock Playwright, and the real-backend Playwright project) — the same steps as the `npm run quality:frontend` aggregate script, run one by one rather than via that single command.

A second, real-backend Playwright project (`tests/e2e/real/`) runs the same dashboard/analytics/docs UI against the actual FastAPI app (`tests/e2e/real_backend/serve_real_app.py`) instead of the fixture mock server — only ASR inference and language-detection are patched to deterministic fakes, so routing, history/telemetry persistence, settings, and the auth middleware are exercised for real. Like the rest of the Playwright suite, this must run inside the Docker test image via the repository's Docker quality wrapper (`scripts/ci/build-and-test.sh` / `scripts/ci/build-and-test.ps1`, which build `docker/Dockerfile.test` and run `tests/run_suite.sh` inside it) rather than `npm run test:e2e:real` directly on the host.

By default `tests/run_suite.sh` always runs this real-backend project (`npm run test:e2e:real`). Setting `SKIP_REAL_E2E=1` in the environment skips just that step, leaving every other gate (lint, Vitest, fixture-mock Playwright, coverage, etc.) mandatory; it's intended for local iteration only — CI and release workflows never set it, so the real-backend project always runs there.

### CI Parallelization & Caching

`tests/run_suite.sh` is stage-selectable via the `PIPELINE_STAGE` environment variable (`all` by default — used by the local wrappers above — or one of `lint`, `python-tests`, `js-unit-tests`, `e2e-fixture`, `e2e-real`, `real-audio`, `real-audio-stress`; the two real-audio stages need a live service and are never part of `all`). `.github/workflows/ci.yml` uses this to run each stage as its own parallel job (all depending on a `build-image` job that populates a shared `type=gha` BuildKit cache), instead of one long sequential job — a `sonarqube` job then analyses the tree with the coverage both test stages produce, and a `publish` job gates release/production-image steps on every stage job succeeding, including that one. The `lint` stage's ~24 independent tools also run concurrently against each other (not just across jobs) via background shell jobs. A named Docker volume (`whisper-pro-asr-tool-cache`) persists ESLint/Stylelint/ruff/pytest run-time caches across separate local runs; local Docker builds use `docker buildx build --cache-from/--cache-to=type=local` (mirroring CI's `type=gha` cache) so repeat local builds are fast too.

## Local Hardware Validation

Every automated test mocks the ASR engine, so a broken accelerator path -- wrong CUDA
major, missing ONNX Runtime, a model that loads but decodes garbage -- still passes them
all. **When testing on a local machine, always run the real-engine accuracy test:**

```bash
# 1. Bring up the stack for the target the audit recommended (BUILD_TARGET in .env):
#    cpu | intel | intel-xpu | nvidia | nvidia-intel | nvidia-whisperx | full
#    Read only BUILD_TARGET, without executing .env. `. ./.env` runs the whole file as
#    shell and exports every variable in it; the one value needed here is the target the
#    override filename interpolates. Compose still reads .env itself for the container.
BUILD_TARGET="$(sed -n 's/^[[:space:]]*BUILD_TARGET[[:space:]]*=[[:space:]]*//p' .env | tail -n1 | tr -d '\"'\''\r')"
case "$BUILD_TARGET" in
  cpu|intel|intel-xpu|nvidia|nvidia-intel|nvidia-whisperx|full) ;;
  *) echo "BUILD_TARGET in .env is missing or unsupported: '$BUILD_TARGET'" >&2; exit 1 ;;
esac
docker compose -f docker-compose.yml -f "compose/docker-compose.${BUILD_TARGET}.yml" up -d

# 2. Run the real-engine checks through the Docker test image, never on the host.
RUN_REAL_ASR=1 PIPELINE_STAGE=real-audio scripts/ci/build-and-test.sh          # smoke, <20 min
RUN_REAL_ASR=1 PIPELINE_STAGE=real-audio-stress scripts/ci/build-and-test.sh   # full matrix, ~2h
```

`compose/docker-compose.nvidia.yml` is not a default: the override has to match `BUILD_TARGET`, or
an Intel, AMD or CPU host either fails to start or silently validates the wrong thing. Run
`scripts/audit_hardware.sh` first if you are unsure which one applies.

The `real-audio` stage posts `tests/e2e/fixtures/speech_known_text.wav` to the running
service and asserts the transcript contains both known sentences:

- *"The quick brown fox jumps over the lazy dog."*
- *"Whisper Pro ASR is running a hardware acceleration test on this machine."*

Skipped unless `RUN_REAL_ASR=1`, so it never slows CI. Override the target with
`WHISPER_BASE_URL`, and raise `REAL_ASR_TIMEOUT` if a cold-cache model download is slow.

That fixture is English only. `tests/real_audio/` extends the same live-service checks
across the multilingual audio matrix -- real neural speech per language, code-switched
clips, degraded and malformed audio, and a 20-minute long-form stress clip gated to hosts
with an accelerator (its opt-in gate covers NVIDIA and Intel).

That is what `PIPELINE_STAGE=real-audio` selects above -- a representative subset
finishing in under 20 minutes. `real-audio-stress` runs the full matrix (~2 hours) and the
20-minute long-form clip.

See [docs/SETUP.md](SETUP.md) for the tier contract, the fixture generator and the
environment variables.

A correct transcript proves decoding works, not that the accelerator was used -- CPU
fallback transcribes correctly too. Confirm acceleration with `nvidia-smi
--query-compute-apps` (CUDA) or `intel_gpu_top` (Intel).

## Python Quality Gates

Backend quality checks run in CI and local parity scripts with a strict lint stack. Like the frontend gates above, these run exclusively inside the Docker test image via `scripts/ci/build-and-test.sh` / `scripts/ci/build-and-test.ps1` (which build `docker/Dockerfile.test` and run `tests/run_suite.sh` inside it) — the commands below are the actual steps `tests/run_suite.sh` executes in-container, shown for reference, not meant to be run directly on the host.

Local parity pipeline runs (`scripts/ci/build-and-test.sh` and `scripts/ci/build-and-test.ps1`) always regenerate and overwrite `docs/assets/coverage.svg` from the latest successful coverage results.

```bash
python3 -m ruff format --check .
python3 -m ruff check .
python3 -m flake8 modules holywhisper.py tests tests/check_coverage.py
python3 -m pylint modules holywhisper.py
python3 -m pylint --rcfile=tests/config/pylintrc tests tests/check_coverage.py
find . -name '*.py' -not -path './.git/*' -not -path '*/__pycache__/*' -print0 | xargs -0 -r python3 -m radon cc -n B
hadolint Dockerfile docker/Dockerfile.test
# Every shell script, discovered. The three remote-driving scripts exclude SC2016/SC2088:
# there the flagged pattern is the correct one, because the command string is expanded on
# the remote host rather than locally.
mapfile -d '' -t sh < <(find scripts tests .agents -name '*.sh' -type f -print0 | sort -z)
shfmt -d "${sh[@]}"
shellcheck -x $(printf '%s\n' "${sh[@]}" | grep -vE 'remote_validate|setup_(linux|macos)_remote')
shellcheck -x -e SC2016 -e SC2088 scripts/remote_validate.sh scripts/setup_linux_remote.sh scripts/setup_macos_remote.sh
npm run lint:html
npm run lint:css
pwsh -NoLogo -NoProfile -Command "$issues = Invoke-ScriptAnalyzer -Path scripts -Recurse -Settings ./.config/PSScriptAnalyzerSettings.psd1; if ($issues) { $issues | Format-Table ScriptName,Line,Severity,RuleName,Message -AutoSize; exit 1 }"
```

Cyclomatic complexity policy is strict: any Radon result with rank `B` or worse fails CI and local parity build pipelines. Required baseline is 100% rank `A` (complexity <= 5).

Ruff and Flake8 policy are strict at `140` columns, with no ignore directives.

**Zero inline suppressions.** `scripts/ci/check-inline-ignores.py` fails the build on any
`# pylint: disable`, `# noqa`, `# type: ignore`, `# pragma: no cover` or `shellcheck
disable` anywhere in the tree. Where a check genuinely does not apply, the exemption is a
reviewable line in a config file rather than an invisible comment:

- Production code is linted with `pyproject.toml's [tool.pylint]`, which disables nothing.
- Tests are linted with `tests/config/pylintrc`, which relaxes exactly six checks that make a
  test suite unwritable otherwise (`protected-access` — reaching into internals is the
  unit under test; `attribute-defined-outside-init` — pytest sets state in fixtures;
  `too-few-public-methods`; `duplicate-code`; `unused-argument`, because a test double
  must mirror the real callee's keyword names even for parameters it ignores; and
  `consider-using-with`, because a stand-in for `open` must return a live handle).
- A deferred import uses `importlib.import_module(...)` rather than a function-level
  `import` statement, which neither ruff nor pylint flags.
- A deliberately broad handler catches through a module constant,
  `_ANY_EXCEPTION = (Exception,)` (see `modules/core/pcm_helpers.py`). The earlier
  `except tuple([Exception])` spelling satisfied pylint but is a SonarQube finding
  (python:S7496), so it is gone from the tree.

`.config/.gitleaks.toml`, `.config/.taplo.toml`, `.config/.yamllint` and the checker's own `EXCLUDE_DIRS` share one
exclusion set for the gitignored local caches (`.fixture-tooling/`, `model_cache/`,
`test_data/`). Those hold third-party source and do not exist on a CI runner, so scanning
them made these gates pass in CI and fail on a developer machine.

## GitHub Releases

Pushing a semver tag `vMAJOR.MINOR.PATCH` runs `.github/workflows/ci.yml`, which:

1. Verifies `docs/releases/vMAJOR.MINOR.PATCH_github_description.md` exists.
2. Checks the tag version matches `pyproject.toml`, `package.json`, and `modules/core/config.py`.
3. Publishes the Docker image, then creates the GitHub Release via `gh release create` with that file as `--notes-file` (title = first `#` heading).

Do not rely on auto-generated GitHub release notes; curate the description before tagging.

Coverage policy for monitored dashboard and analytics JavaScript files (`modules/monitoring/templates/dashboard/**/*.js` and `modules/monitoring/templates/analytics/**/*.js`):

- Per-file minimum `90%` for `lines` and `statements`.
- CI fails when any monitored file drops below threshold.

## 🚀 Key Features

### 🗣 Speaker Diarization

- **WhisperX Integration**: Identify who said what with automatic speaker diarization powered by WhisperX alignment and PyAnnote speaker segmentation.
- **Speaker Labels**: Output formats (SRT, VTT, TXT, TSV) include speaker identification labels (e.g., `[SPEAKER_00]: Hello world`).
- **Configurable Speakers**: Control diarization with `min_speakers` and `max_speakers` parameters for optimal speaker count estimation.
- **Graceful Fallback**: If diarization fails or no token is configured (`DIARIZATION_HF_TOKEN`), the system seamlessly falls back to standard transcription.

### Precision Architecture

- **Multi-Backend Support**: Specialized optimization profiles for **NVIDIA CUDA**, **Intel OpenVINO**, and **Generic CPU** runtimes. AMD GPUs have no HolyWhisper image for now and run the `cpu` image.
- **Nesting-Safe Hardware Orchestration**: Complex pipelines (UVR → ASR → Diarization) share a single hardware claim without deadlocking, via dedicated non-locking "_direct" entry points for internal sub-stages. Top-level task dispatch is gated by the global `STATE.model_lock` semaphore (`model_lock_ctx` in `modules/inference/runtime/model_manager.py`), while which specific hardware unit gets assigned is tracked separately via `STATE.hw_pool`.
- **FFmpeg 9.0.3 Integration**: The production and Docker test images compile the signed upstream FFmpeg 9.0.3 release, with optimized hardware-accelerated decoding. All media (MKV, AVI, MP4, etc.) is automatically standardized to **16kHz Mono WAV** using the `utils.py` core before entering the AI pipeline for maximum accuracy.

### Advanced Intelligence

- **FIFO Fairness with Priority Yielding**: Tasks are processed in arrival order within the same priority tier. High-priority language detection still preempts ASR when needed, but detect-language requests are also processed FIFO among themselves.
- **Deterministic Dashboard Ordering**: Active and historical task cards are rendered in arrival order (`start_time`) so operators see the same sequence tasks entered the system.
- **Intel ASR Chunking & Streaming**: Refactored OpenVINO engine transcription to split long media files dynamically into structured chunks guided by speech VAD timestamps, ensuring stability on very long movies.
- **UVR Chunk Progress Tracking**: Computes and emits real-time preprocessing progress updates per UVR chunk to keep the dashboard progress bar fluid during vocal separation.
- **Graceful Temp-Storage Fallback**: Establishes a 2GB minimum free space threshold and 1.5x file-size headroom multiplier; both tmpfs and persistent fallback storage are validated so insufficient capacity fails early instead of causing an ENOSPC crash.
- **Cooperative Pre-emption**: High-priority operations (such as language detection) pause long-running ASR at deterministic checkpoints, including pre-vocal-separation, HQ-prep FFmpeg progress boundaries, and pre-inference, ensuring responsive API behavior under saturation. A paused task holds no worker channel: a decode that is asked to pause closes its stream and resumes on what is left, so the priority task's own inference is never waiting on the task it paused.
- **Consolidated Batch Montage**: Consolidates multiple sampling targets into a single high-density montage. This allows for a **single-pass UVR isolation** across multiple non-contiguous segments, eliminating repeated model loading overhead.
- **Global VAD & In-Memory Slicing**: Features a unified Voice Activity Detection scan across the entire montage (built once via FFmpeg concat into a single file). Individual probe segments are then sliced from that montage as **NumPy arrays in memory** rather than re-extracted to disk per slice, significantly reducing VAD overhead.
- **Customizable ASR Parameters**: Fine-tune transcription with `initial_prompt` (context guidance), `vad_filter` (silence suppression), and `word_timestamps` (word-level timing).
- **Subtitle Layout Control**: Custom character-per-line wrapping (`max_line_width`) and max line block limits (`max_line_count`) for SRT/VTT output; without `max_line_width`, `/asr` lays cues out (with `max_line_count` overriding its line limit) to 42 characters × 2 balanced lines with readable durations, unless word highlighting is on (`SUBTITLE_DEFAULT_LAYOUT`).
- **Plex-Compatible AI Subtitle Tagging**: All subtitle output filenames use the `<source>.<language>-ai.<format>` naming convention (e.g. `movie.en-ai.srt`). The `-ai` suffix leverages the ISO 3166-1 country code for Anguilla (`AI`), which Plex's regional layout parser maps to display subtitles as `<Language> (AI)` — e.g. `English (AI)`, `Spanish (AI)`. Works for all languages and both transcription and translation tasks, preventing fall-through to `xx (Unknown)` in Plex.
- **Subtitle Word Highlighting**: `subtitle_highlight_words=true` renders the currently-spoken word in a highlight color within SRT/VTT blocks, automatically enabling word-level timestamps.
- **Optional Subtitle Promo Card**: Off by default. With `SUBTITLE_PROMO_ENABLED=true`, prepends a short promo subtitle block (`"Made with HolyWhisper"` unless you set your own text) to SRT and WebVTT outputs, with a configurable duration.
- **Smart Model Lifecycle**: Configurable `MODEL_IDLE_TIMEOUT` keeps models warm in memory for rapid response to bursty workloads. A deferred cleanup timer starts only after the last task completes, and is automatically cancelled and rescheduled when new tasks arrive.
- **Deferred Persistence Engine**: Protects SSD longevity by buffering task history and telemetry in RAM, only syncing to physical storage after 10 tasks or 1 hour of activity.
- **Fail-Safe Dual-Path VAD**: Intelligent logic that verifies speech presence on both isolated and raw audio, selecting the optimal path automatically based on signal clarity.
- **Squared-Confidence Voting**: Softmax probabilities are squared before aggregation, punishing low-confidence noise (e.g., spurious NO/NN hallucinations) so the dominant candidate wins the vote without a dedicated confusion-matrix lookup.
- **Unified Session Orchestration**: Integrated task and queue tracking ensures that hardware resources are only reclaimed when the system is fully idle (zero active or waiting tasks).
- **Proactive Resource Reclamation**: Automatically offloads heavy models and clears hardware caches (CUDA/NPU) only when the queue is empty, with reclaim logs reporting both process RSS and CUDA VRAM deltas when NVIDIA telemetry is available.
- **Weighted Multi-Segment Voting**: Aggregates probabilities from multiple zones with confidence-weighted averaging for industrial-strength accuracy.
- **Advanced Memory Hygiene**: Implements a "Nuclear Purge" strategy using `malloc_trim` and ctranslate2 cache clearing to keep idle memory low even after heavy ASR sessions.
- **Telemetry Downsampling**: Dual-layer downsampling (server-side and client-side) caps telemetry chart data at 300 points, ensuring smooth dashboard rendering even after extended operation.
- **Centralized Storage Hygiene**: Features a thread-local tracking system that registers every transient asset (uploads, HQ prep files, isolated stems) created during a request. The system ensures a **100% cleanup rate** by purging all tracked files immediately upon request completion or failure.
- **On-Demand History Tiering**: Implements a dual-tier storage strategy. The dashboard and RAM are strictly capped at the last 20 tasks, while a durable history of up to 1000 tasks is maintained on the persistent volume.
- **Model Download Integrity & Self-Healing**: Downloaded runtime models and assets with dedicated verification pipelines (Faster-Whisper, OpenVINO, Silero VAD, UVR vocal separation ONNX) undergo rigorous structural sanity, minimum size, and SHA-256 integrity verification. Any detected corruption triggers an automatic purge and one bounded reload attempt; failures remain visible without retry loops.
- **Hardened Diagnostic Logging**: System logs (`whisper_pro.log`) are redirected to the persistent state volume with real-time flush-to-disk logic. Log downloads are served via atomic in-memory reads to prevent `RuntimeError: Response content longer than Content-Length` failures that occur when the log file is actively written during download. Zero-caching headers ensure the latest diagnostic data is always delivered.

### Production Ready

- **OpenAI Standard API**: Drop-in compatible with the OpenAI whisper specification, allowing immediate integration with existing clients.
- **Endpoint Taxonomy (Contract)**: `/asr` and `/v1/audio/...` are equivalent standard-priority ASR surfaces, while `/detect-language` (and alias `/detectlang`) is the high-priority language-identification surface.
- **Interactive Documentation**: Full OpenAPI/Swagger interface available at `/docs` for testing and endpoint exploration.
- **Live SRT Streaming**: Features a real-time, auto-scrolling SubRip (SRT) display during processing, providing immediate visual feedback identical to the final output.
- **Persistent History Dashboard**: Maintains a durable log of all ASR and Language Detection tasks, including the hardware unit used for each completed task. The most recent 1,000 completed tasks are kept on disk (a fixed limit), and their transcriptions can be downloaded as `.srt` files directly from the dashboard.
- **Industrial Telemetry**: Real-time progress monitoring, including completion percentages (%), segment counts (`Seg 11 | 01:20 / 05:00`), active processing stages (e.g., UVR Preprocessing, Transcribing), and detailed hardware state reporting. NVIDIA usage is sourced from `nvidia-smi`; AMD GPU utilization is tracked by task and preprocessor activity inference (reporting `100%` when busy, `0%` when idle); Intel GPU and NPU utilization prefer native device counters before falling back to Windows performance counters or task/activity inference when needed.
- **Granular Performance Auditing**: Every task provides a detailed breakdown of its execution phases, including exact time spent in **Queue**, **Vocal Isolation**, and **AI Inference**.
- **Sentry Crash Reporting & Analytics (off by default in this build)**: Nothing is sent unless you set `SENTRY_DSN` to a Sentry project of your own; no DSN ships in the image, unlike upstream v1.6.1, where reporting is on by default. With a DSN set it sends crashes, dashboard JS errors and a fixed catalog of product events (`app.started`, `task.completed`, `task.failed`, `engine.init_failed`, `engine.device_unavailable`, `task.preempted`, `dashboard.js_error`) with PII scrubbed. Turn it off again with `SENTRY_ENABLED=false` or the dashboard Settings switch. See [docs/OBSERVABILITY.md](OBSERVABILITY.md).
- **Material 3 Expressive Dashboard**: `/dashboard` and `/analytics` share one Material 3 Expressive layer (`modules/monitoring/templates/m3_expressive.css`, merged last by `template_loader`): the M3 color roles the dashboard uses, with tonal surface containers, the expressive shape scale (up to 48px corners, shape-morph on press), spring-approximated motion via CSS `linear()` easing, Roboto Flex emphasized typography, Material Symbols Rounded icons with animated FILL, a connected button-group tab bar, wavy busy progress, and `prefers-reduced-motion` support. A comprehensive monitoring interface at `/dashboard` (or the root `/` when accessed via browser) featuring live task progress bars, system resource visualization, real-time auto-scrolling logs, and a **Live Refresh** toggle with fixed polling intervals (1s, 2s, 5s, 10s).
- **Bazarr Optimized**: Purpose-built for high-volume subtitle automation with stable SRT, VTT, and verbose JSON output formats.

---

### 🧩 Hardware Compatibility Matrix

| Pipeline Stage | CPU (Generic) | NVIDIA (CUDA) | Intel iGPU / Arc | Intel NPU |
| :--- | :---: | :---: | :---: | :---: |
| **Media Standardization** | ✅ | ✅ | ✅ | ✅ |
| **Vocal Isolation (UVR)** | ✅ | ✅ | ✅ (OpenVINO) | ✅ (OpenVINO) |
| **VAD Verification** | ✅ | ✅ | ✅ | ✅ |
| **Whisper ASR Inference** | ✅ | ✅ | ✅ *engine-dependent, see below* | ⚠️ (CPU unless the model runs on the NPU, see below) |
| **Speaker Diarization** | ✅ `full` image | ✅ `full`, `nvidia-whisperx` | ✅ `full` image | ✅ `full` image |

✅ measured on real hardware (by upstream; HolyWhisper itself is tested on an Arc A380 and the CPU) &nbsp;·&nbsp; ⚠️ works, but on CPU. AMD GPUs run the `cpu` image.

**Intel ASR depends on the engine, not just the device.** Measured on a Core Ultra 255H
(Arc 140T iGPU + AI Boost NPU) against a 20-minute clip:

| Engine | Where ASR actually runs on Intel |
| :--- | :--- |
| `INTEL-WHISPER` (OpenVINO) | **On the iGPU.** On the NPU only when the model actually runs there: a startup check tries it, and an NPU that can't run it leaves ASR on the CPU while the NPU keeps vocal isolation. The only *Whisper* engine that accelerates ASR on Intel in the standard image -- PARAKEET/CANARY below also reach the iGPU -- and ~1.7x faster than the CPU-fallback engines on the same box. |
| `FASTER-WHISPER` | CPU (int8). CTranslate2 has no Intel GPU backend. |
| `OPENAI-WHISPER` | CPU — unless you use the `intel-xpu` image, which adds the XPU torch build and runs it on the GPU. **Requires Arc (Alchemist) or newer**; on older iGPUs torch reports XPU as available and then fails to execute. |
| `PARAKEET` / `CANARY` | NeMo model on the iGPU through ONNX Runtime's OpenVINO provider (fp32; measured 9x real time for Parakeet on UHD Graphics); the Whisper companion on the CPU. The NPU unit runs them on the CPU. |

The **NPU accelerates vocal isolation (UVR)**, not ASR: with `ASR_PREPROCESS_DEVICE=NPU`,
UVR runs on `Intel(R) AI Boost` while ASR goes to the iGPU or CPU per the table above.

> [!IMPORTANT]
> **AMD GPUs aren't supported for now.** HolyWhisper ships no ROCm image, so an AMD host runs
> the `cpu` image and everything runs on its CPU. The detection and metrics code is still in
> the service.

### System Architecture

The service utilizes a **Heterogeneous Model Pool** to orchestrate tasks across NVIDIA GPUs, Intel GPUs and NPUs, and CPUs simultaneously (AMD GPUs run the `cpu` image), with integrated WhisperX diarization and configurable model lifecycle management. For a deep dive into the processing pipelines, resource locking, and hardware acceleration logic, see the [Technical Architecture](ARCHITECTURE.md) documentation.

> [!TIP]
> View the [Concurrency & Resource Orchestration](CONCURRENCY.md) guide for details on parallel preprocessing and pre-emption.

---

## Prerequisites

- **Silicon**: Any CPU or Intel GPU/NPU or NVIDIA Pascal+ GPU.
- **Environment**: Docker Engine 20.10+ / Docker Desktop.
- **NPU Requirements**: Latest Intel NPU driver package (NPU Plugin).

## Configuration Reference

The service is highly tunable via environment variables in `docker-compose.yml`.

[docs/SETTINGS.md](SETTINGS.md) lists every variable the service reads, including the many not in this table, with a link to where each is described.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| **Runtime Control** | | |
| `ASR_DEVICE` | `AUTO` | Inference target: `AUTO`, `CUDA`, `GPU` (an Intel GPU), `NPU` (an Intel NPU) or `CPU`. `AMD` is accepted too, but no HolyWhisper image drives an AMD GPU. The settings API refuses any other value. |
| `ASR_PREPROCESS_DEVICE` | `AUTO` | Inference target: `AUTO`, `NPU`, `GPU`, or `CPU`. AUTO uses the next available accelerator (CUDA, then an Intel NPU or GPU reported by OpenVINO) and falls back to CPU when needed. |
| `ASR_MODEL` | `Systran/faster-whisper-large-v3`; `large-v3-turbo` when it's unset (or empty) and `FASTER-WHISPER` runs on the CPU; `OpenVINO/whisper-large-v3-turbo-fp16-ov` for `INTEL-WHISPER` when unset | Model ID (HuggingFace) or local path. Left unset or empty on a host whose ASR runs with `FASTER-WHISPER` on the CPU, the default is large-v3-turbo. Two `INTEL-WHISPER` cases differ: (1) on a host with no Intel GPU or NPU, `INTEL-WHISPER` falls back to `FASTER-WHISPER` on the CPU and gets turbo; (2) `INTEL-WHISPER` itself uses OpenVINO weights: by default large-v3-turbo's fp16 export (`OpenVINO/whisper-large-v3-turbo-fp16-ov`, pinned to one revision, cached in `whisper-openvino-turbo`), on an Intel GPU, an NPU, or the CPU after an NPU that can't run the model. Setting `ASR_MODEL=Systran/faster-whisper-large-v3` keeps `INTEL-WHISPER` on the earlier default, large-v3 (`OpenVINO/whisper-large-v3-fp16-ov`, pinned, in `whisper-openvino`, where an existing cache already has it). On the Arc A380, turbo decoded nine titles about 3.2× faster than large-v3 with its worker at about 2 GB instead of 5–6.7 GB, at WER 0.187 against 0.178 ([docs/TUNING.md](TUNING.md#large-v3-turbo-on-an-intel-gpu)). The `PARAKEET`/`CANARY` Whisper companion keeps large-v3. **Turbo can't translate**: it was trained to transcribe only, and asked to translate it returns the source language. So a translate request (`task=translate`, `/v1/audio/translations`) on a unit running turbo, the CPU or INTEL default, runs on large-v3 instead: the unit swaps to large-v3 for the request and back afterwards (`TRANSLATE_WITH_LARGE_V3`, on by default). With the swap off, it's refused with HTTP 400 and a message saying so, never answered in the wrong language. On `FASTER-WHISPER` (CPU), turbo is kept in its own CTranslate2 cache directory (`whisper-turbo`) and runs with a 0.3 speech threshold unless `VAD_THRESHOLD` is set: on five CPU titles, 2189 spoken lines of 2400 kept against large-v3's 2153 at WER 0.142 against 0.148. Turbo was about 3x faster than large-v3 (measured at 0.5; 0.3 decodes more speech) ([docs/TUNING.md](TUNING.md#large-v3-turbo-on-the-cpu)). Set `ASR_MODEL` to any value, `Systran/faster-whisper-large-v3` included, to choose the weights yourself. With `PARAKEET`/`CANARY` this is the **Whisper companion** that answers language detection and every language the NeMo model does not cover. |
| `ASR_ENGINE` | `INTEL-WHISPER` in the `intel` images, else `AUTO` | Selects ASR backend engine. Options: `AUTO`, `FASTER-WHISPER`, `INTEL-WHISPER`, `OPENAI-WHISPER`, `WHISPERX`, `PARAKEET`, `CANARY`. `AUTO` resolves to `FASTER-WHISPER` on every host. Invalid values fail startup. |
| **NVIDIA NeMo engines** (`PARAKEET` / `CANARY` only) | | |
| `NEMO_MODEL` | *(family default)* | `nemo-parakeet-tdt-0.6b-v3` (PARAKEET default, 25 languages), `nemo-parakeet-tdt-0.6b-v2` (English only), `nemo-canary-1b-v2` (CANARY default). Anything outside this pinned catalog, or from the other family, is refused and the default loads. |
| `NEMO_QUANTIZATION` | `AUTO` | `AUTO` = fp32 on CUDA and Intel GPU, int8 on the CPU (accelerators are slower at int8, not faster: Parakeet int8 ran 7.6x real time on CUDA against 123x fp32, and the OpenVINO GPU plugin cannot execute the int8 graph). `INT8` / `FP32` force one everywhere. |
| `NEMO_MAX_CHUNK_SEC` | `20` | Longest audio per model call (5-30 s). Longer speech is cut at its quietest point. |
| `NEMO_BATCH_SIZE` | `4` | Chunks per model call (1-32). More is faster and needs more device memory. |
| `NEMO_COMPANION_DEVICE` | `AUTO` | Where the Whisper companion runs: `AUTO` = the same unit; `CPU` keeps it off a card too small for both models. |
| `NEMO_GPU_MEM_LIMIT_MB` | `0` | Cap on ONNX Runtime's CUDA arena (0 = unbounded). On an 8 GB card set e.g. `3072` together with `NEMO_COMPANION_DEVICE=CPU`. |
| `HYBRID_ENGINES` | `false` | Off by default. On a host with both an NVIDIA GPU **and** an Intel GPU/NPU, `true` lets each unit run its native engine in its own worker so both accelerators stay busy -- at the cost of the engine depending on which unit serves a request. Ignored on single-vendor hosts. |
| `VOCAL_SEPARATION_MODEL` | `UVR-MDX-NET-Inst_HQ_3.onnx` | audio-separator model filename. A name the library doesn't list loads as an MDX model from a `.onnx` of that name in the UVR model folder (`<model cache>/preprocessing_models`), for example an INT8 copy of HQ_3. Such a file has no checksum to verify against, and a name containing `UVR-MDX-NET-Inst_HQ_3` gets HQ_3's parameters. |
| `ASR_BATCH_SIZE` | `1` | Number of segments processed per pass. |
| `ASR_BEAM_SIZE` | `5` | Decoding beam width (Search depth). |
| `DEBUG` | `false` | Enables verbose stack traces and debug logging. |
| **Diarization** | | |
| `DIARIZATION_HF_TOKEN` | *(empty)* | Hugging Face token for speaker diarization (PyAnnote models). |
| **Transcription Tuning** | | |
| `INITIAL_PROMPT` | *(multilingual)* | Default context prompt to guide Whisper transcription. |
| `VERIFY_RUNTIME` | `true` | Prove the NPU can execute before reporting it. It builds a Whisper pipeline happily and then fails every request, so this runs one warmup inference at startup and falls ASR back to the CPU when it fails. Set `false` only to skip that check -- an `ASR_DEVICE=NPU` host then serves 500s while the banner names a device nothing ran on. |
| `MODEL_IDLE_TIMEOUT` | `300` | Seconds to keep models loaded after last task (0 = immediate offload). |
| `INTEL_ASR_CHUNK_DURATION` | `300` | Chunk duration in seconds for Intel Whisper transcription. |
| `INTEL_HOLE_REDECODE` | `true` | `INTEL-WHISPER` only, where the speech mask is on. After each chunk's decode, a stretch with at least 8 s of audio the mask kept and fewer than 0.4 words a second (a gap, or a segment with the gaps around it) is decoded again as its own clip, and the re-decode goes in when it has at least twice the words and three, repeats no line three times and doesn't echo the style text. On an Arc A380, full-film decodes skipped about 30 s of clear dialogue that decodes in full alone (10 Cloverfield Lane 0:20:18, 3 Men and a Baby 1:03:52). `false` turns it off. |
| `INTEL_WORD_TIMESTAMPS` | `true` in the `intel` images, else `false` | `INTEL-WHISPER` only. Builds the OpenVINO pipeline with word-level timestamps, so `word_timestamps=true` (and `subtitle_highlight_words`) return a `words` list per segment, as the other engines do. Off outside the `intel` images: the word-timing pipeline runs a decomposed decoder cross-attention on every request, including ones that ask for no words. Requires `alignment_heads` in the model's `generation_config.json` (the default `OpenVINO/whisper-large-v3-turbo-fp16-ov` export has them, as does `OpenVINO/whisper-large-v3-fp16-ov`); without them, or if the device cannot build that pipeline, it is logged at ERROR and the engine starts without word timings. |
| `INTEL_WORD_LEAD_SEC` | unset: 0.17 for large-v3, 0.08 for large-v3-turbo | `INTEL-WHISPER` with `INTEL_WORD_TIMESTAMPS` only. Up to this many seconds added to every word time; a word near the end of its audio moves only as far as that end. OpenVINO's word timings (the openai-whisper DTW method) run early by a steady amount, about 0.17 s at the start and 0.19 s at the end against Parakeet on a full film, inside phrases as well as after pauses; adding 0.17 s roughly halved the mean start error (0.20 s to 0.12 s). `0` turns it off; values outside 0–0.5 fall back to 0.17. A JSON answer with the engine's own words reports the value applied as `word_lead_corrected_sec`, next to `word_timing: "dtw"` (see [docs/API.md](API.md)); words re-aligned by diarization report `word_timing: "align"` and no lead. Turbo leads by less: on 20 plugin-style windows its words, with 0.17 s added, sat 0.09 s after Parakeet's where large-v3's sat 0.02 s after, so unset, turbo gets 0.08 s. Set, one value applies to every model. |
| `INTEL_KEEP_DRIFTED_GRID_WORDS` | `false` | `INTEL-WHISPER` with `INTEL_WORD_TIMESTAMPS` only. Decoding greedily, Whisper can slide a run of whole-second grid segments seconds away from its speech. Its words then sit more than 2 s outside their segments and are taken off as if the run were a hallucination, so `INTEL_SEGMENT_TIMING` can't move it back. On, a run of two or more such segments keeps its words when every segment is the same distance from them (within 1 s) and they lie over no other segment's words; a lone far-off segment still loses its words. Off by default until confirmed on GPU output; every run found is logged at INFO either way. |
| `INTEL_WORKER_GPU_MEM_LIMIT_MB` | *(sized from the card)* | `INTEL-WHISPER` in an isolated worker (the default). With word timestamps, OpenVINO GenAI keeps the GPU memory it needed for the longest token run decoded in one 30 s window and never releases it ([openvino.genai#5263](https://github.com/openvinotoolkit/openvino.genai/issues/5263)): on an Arc A380 (6 GB) one clip with a 511-token repetition loop added 1.6 GB, and once a long-running worker spilled past the card's memory, decoding slowed from about 0.1x to over 2x real time until a restart. The worker reads the GPU memory it holds from its DRM fdinfo after every request (logged at INFO) and is recycled, between requests, once that reaches the limit and has grown at least 256 MiB above the lowest reading since load (so a limit below what the model alone needs does not recycle it after every request). Unset or empty, the limit is the memory OpenVINO reports for the worker's GPU (`GPU_DEVICE_TOTAL_MEM_SIZE`) minus `INTEL_WORKER_GPU_MEM_HEADROOM_MB`, or 5500 MiB when that can't be read (and never more than the card's own memory, if the headroom is as large as the card). On an integrated GPU (UHD, Iris Xe, Meteor Lake Arc), whose reported memory is a share of system RAM, it is also 5500 MiB; set this yourself to fit how much RAM you can spare. The log names the limit and where it came from once per worker. A number here wins over all of these. A recycle costs one pipeline rebuild (about 5 s), and each is logged with how many happened in the last hour; several an hour mean the limit is too tight for the card's working set. `0` turns it off. |
| `INTEL_WORKER_GPU_MEM_HEADROOM_MB` | `284` | With `INTEL_WORKER_GPU_MEM_LIMIT_MB` unset, the MiB of the card's reported memory kept free of the worker, for the driver and a video transcode sharing the card. The limit is the reported memory minus this, rounded: an Arc A380 (6 GB) reports 5783.6 MiB, so it gets 5500 MiB, the limit measured on that card; a card reporting 7800 MiB gets 7516, one reporting 15500 MiB gets 15216. Raise it to leave more room for other GPU work. |
| `INTEL_WORKER_RECYCLE_REQUESTS` | `50` | `INTEL-WHISPER` in an isolated worker. Where the worker's GPU memory can't be read (no DRM fdinfo), it is recycled after this many word-timestamp requests instead. `0` turns it off. |
| `INTEL_REPETITION_PENALTY` | `1.15` | `INTEL-WHISPER` only. Repetition penalty for greedy decoding, a guard against runaway loops. It applies whenever the resolved beam width is 1: on the NPU device, on a GPU unless `INTEL_GPU_BEAM_SEARCH` is on, and on any device when the request or `ASR_BEAM_SIZE` sets 1 (including a GPU with the switch on). With a beam width above 1 it is not applied, since OpenVINO GenAI rejects a repetition penalty together with beam search: that is a GPU with `INTEL_GPU_BEAM_SEARCH` on, and the CPU that an NPU unit falls back to when it cannot execute the model. That fallback is the only case in which this engine decodes on a CPU; it cannot be selected. `1.0` turns it off; values outside 1.0–2.0 fall back to 1.15. |
| `INTEL_MAX_NEW_TOKENS_EN` | `224`; `448` for large-v3-turbo on a GPU | `INTEL-WHISPER` only. The most tokens decoded in one 30 s window (OpenVINO GenAI `max_new_tokens`, which applies per window) for a request in English (`en`, `English`, or with a region tag such as `en-US` or `en_GB`): the request's language, or one detected before decoding. `448`, Whisper's own limit, is no cap. A window that loops runs on to the cap, and with word timestamps the worker keeps the GPU memory that run needed ([openvino.genai#5263](https://github.com/openvinotoolkit/openvino.genai/issues/5263)). On the CPU, 224 left every English transcript tested unchanged and cut a looping clip from 97 s to 62 s. On an Arc A380, though, 224 made 20 plugin-style windows 7.4% slower in total (16 of the 18 with speech slower), with the same text on 19 of 20. 448 was faster with the same text, but on a two-hour film it left the A380's worker at 6670 MiB, past the card's 5784 MiB, so large-v3 stays at 224 on every device. large-v3-turbo, the INTEL default, gets 448 on a GPU: there 224 gave the same text and was 16% slower on the same 20 windows, and Cars left its worker at 2142 MiB. On the CPU it stays 224. A value set here wins on any device and model ([docs/TUNING.md](TUNING.md#intel-window-token-cap-intel_max_new_tokens_en)). Whole numbers from 1 to 448. Unset or empty means the default for the device and model, silently; any other value is ignored with a warning. Logged at INFO once per device and at DEBUG for each request. |
| `INTEL_MAX_NEW_TOKENS` | `448` | `INTEL-WHISPER` only. The same cap for every other language, and for a request whose language isn't known before decoding: with auto-detection inside the engine, the first chunk is decoded with this and later chunks with the detected language's cap. Dense speech needs the room: Russian at twice normal speed used up to 336 text tokens in a window and lost about 40% of its words at 256. Whole numbers from 1 to 448; `448` is no cap; anything else falls back to 448. |
| `INTEL_GPU_BEAM_SEARCH` | `false` | `INTEL-WHISPER` only, opt-in. Lets an Intel GPU use beam search, at the width `ASR_BEAM_SIZE` (default 5) or the request sets, instead of greedy, so the repetition penalty no longer applies there. With openvino-genai 2026.5.1 it works on an Arc A380 (2026.3.1 failed every beam request). It stays off by default: in one A380 run per file it lowered word error on dialogue but lost lines on a children's show, made line starts less exact and took 1.5–1.8× as long; see [docs/TUNING.md](TUNING.md#intel-beam-search-intel_gpu_beam_search). Keep `HALLUCINATION_COMPRESSION_RATIO` on with it, and `INTEL_BEAM_NO_REPEAT_NGRAM_SIZE` at 0. If a GPU beam decode fails with one of those errors, the engine logs one warning, decodes that chunk greedily (with the request's repetition penalty) and stays greedy, so the request succeeds as long as the greedy decode does. The NPU device itself always decodes greedily; an NPU that cannot execute falls back to CPU, which decodes with beam search. |
| `INTEL_BEAM_NO_REPEAT_NGRAM_SIZE` | `0` | `INTEL-WHISPER` only, beam search only (`num_beams` > 1). Loop guard: no run of this many tokens is decoded twice in one window (OpenVINO GenAI `no_repeat_ngram_size`). `0` leaves it unset; 3–20 are accepted, anything else (1 and 2 would ban ordinary repeated words) is unset. Beam search cannot take `INTEL_REPETITION_PENALTY`, and greedy decoding ignores this one. |
| `INTEL_SEGMENT_TIMING` | `true` | `INTEL-WHISPER` only. Corrects segment times after decoding. A segment start that falls where VAD heard no speech (the audio the engine silenced before decoding) moves to the detector's speech start less 300 ms. Segments the decoder placed on a whole-second grid (a whole number of seconds long (at least 1 s, within 5 ms)) take their edges from their words, when they carry word timings. The audio the model hears is unchanged, so transcripts are identical either way; set `false` for the decoder's raw times. See [docs/TUNING.md](TUNING.md#intel-segment-timing). |
| `INTEL_VAD_MODE` | `compact` | `INTEL-WHISPER` only, and only for requests with `vad_filter` on (the default) whose VAD found speech; otherwise the full audio is decoded as before. `compact` joins the padded speech regions with `INTEL_COMPACT_GAP_SEC` (default 0.5 s) of silence between them, decodes that, and maps segment and word times back, as faster-whisper does, so the decoder never sees long silence. `mask` zeroes non-speech in place and decodes the full timeline; anything other than `mask` is compact. With `INTEL_SEGMENT_TIMING` on, start correction runs on the result in either mode; the speech check (`SPEECH_CHECK`) applies in either mode. The default together with `INTEL_VAD_THRESHOLD=0.3` since 2026-12-14: on ten titles on an Arc A380 the two kept 209 more spoken lines (5370 against 5161 of 6136) and lowered word error against the human subtitles from 0.219 to 0.191, for 10 more lines in silence and less exact line starts: 53.1% → 50.9% of line starts within 0.2 s of the human cue, and 6.1% → 6.9% more than 1 s off, weighted by cues over nine titles (Whose Line's late captions left out; the mean per title is 54.6% → 50.8% and 5.9% → 7.0%, see TUNING). `mask` alone fell into decoder loops over real dialogue that compact ends. See [docs/TUNING.md](TUNING.md#intel-vad-mode-mask-or-compact-intel_vad_mode). |
| `INTEL_VAD_THRESHOLD` | `0.3`, or `VAD_THRESHOLD` when that is set | `INTEL-WHISPER` only. The Silero threshold for a request's speech detection: the decode mask, speech-region splitting, the decode of each gap clip, the resume path and the after-decode speech check. Finding the gaps uses `LD_VAD_THRESHOLD`, as before. Lower lets through quieter, narrated and music-backed speech. A deployment that set `VAD_THRESHOLD` keeps that value on INTEL-WHISPER unless it also sets `INTEL_VAD_THRESHOLD`; every other engine uses `VAD_THRESHOLD` (default 0.5), except FASTER-WHISPER under the CPU turbo default, which uses 0.3 while `VAD_THRESHOLD` is unset (see `ASR_MODEL`). The engine is the one serving the request's unit, so a CPU unit that fell back to faster-whisper follows the FASTER-WHISPER rule. 0–1; anything else falls back. |
| `INTEL_COMPACT_GAP_SEC` | `0.5` | `INTEL-WHISPER`, `INTEL_VAD_MODE=compact` only. Seconds of silence put between joined speech regions, read at startup. A longer gap may read to the decoder as a real pause and make it less likely to start a line where the previous one ended (being measured on the A380); 0 joins regions back to back. An empty value means the default; values outside 0–3, or unparseable ones, fall back to 0.5 with a logged warning. |
| `AGGRESSIVE_OFFLOAD` | `false` | Immediately unload models when idle (overridden by `MODEL_IDLE_TIMEOUT`). |
| `SPEECH_CHECK` | `true` | After decoding, drop a segment whose whole text is a stock hallucination ("you", "Thank you.", "I'm sorry.") when Silero finds no speech near it. |
| `SPEECH_CHECK_PAD_SEC` | `0.3` | How far either side of a segment speech may lie and still count for the speech check. |
| `HALLUCINATION_COMPRESSION_RATIO` | `4.0` | Drop a segment whose text compresses more than this (Whisper's compression ratio, length over zlib-compressed length): a decoder loop such as "a, a, a, …" 220 times. Loops measured 26–44; no real line in the A380 test set went above 2.83. `0` turns it off; values between 0 and 2 fall back to 4.0. |
| **Subtitle Promo** | | |
| `SUBTITLE_PROMO_ENABLED` | `false` | Prepend a promo card to SRT/VTT. |
| `SUBTITLE_PROMO_TEXT` | `Made with HolyWhisper` | Text to display in the promo card. |
| `SUBTITLE_PROMO_DURATION` | `3.0` | Duration (in seconds) to display the promo card. |
| `SUBTITLE_DEFAULT_LAYOUT` | `true` | Lay out SRT/VTT from `/asr` when the request sets no `max_line_width` and no word highlighting, targeting professional subtitle rules: at most 2 balanced lines of 42 characters, broken at punctuation or between phrases where possible; long segments split at word boundaries and timed from word timings when available; cues targeting 1–5 s at up to 20 characters per second, as cue spacing allows, with an 84 ms gap; squeezed one-line cues joined. See docs/API.md. `false` restores one cue per segment. |
| `SUBTITLE_MAX_LINE_WIDTH` / `SUBTITLE_MAX_LINES` | `42` / `2` | Line width and lines per cue for the default layout. |
| `SUBTITLE_MIN_DURATION` / `SUBTITLE_MAX_CPS` / `SUBTITLE_MAX_DURATION` / `SUBTITLE_MIN_GAP` | `1.0` / `20` / `5.0` / `0.084` | Cue hold, reading-speed, length and between-cue gap limits for the default layout. |
| `SUBTITLE_LAYOUT_WORDS` | `auto` | Ask the engine for word timings when the server lays subtitles out and the request leaves `word_timestamps` unset, so cues are timed from the words. The first cue starts at its first word, never before the decoder's segment, the last keeps the segment's end, and split cues follow their words. `auto` asks on `INTEL-WHISPER` with `INTEL_WORD_TIMESTAMPS=true` and on `FASTER-WHISPER` on the CPU. Those were measured with the defaults: INTEL with large-v3, and the CPU with large-v3-turbo at a 0.3 speech threshold (image all-fixes-8949fbe, 2026-12-16: 2197 spoken lines kept without words, 2246 with; the 2189 in the `ASR_MODEL` row is an earlier build). Another model on the CPU gets word timings too, unmeasured; `SUBTITLE_LAYOUT_WORDS=false` turns them off. On four Arc A380 titles, cue starts more than 1 s off the human subtitle fell from 6.8% to 3.9%, and starts within 0.2 s rose from 58.4% to 60.6%, with the words unchanged, for about 7% more decode time. On five CPU titles with faster-whisper, spoken lines kept rose from 2197 to 2246 of 2400, starts within 0.2 s from 50.0% to 51.7%, and lines in silence fell from 6 to 3 ([docs/TUNING.md](TUNING.md#cue-timing-from-word-times-subtitle_layout_words)). In `HYBRID_ENGINES` mode `auto` doesn't ask, since a request may be decoded by another engine; set `true` to have it. `true` asks every engine except WhisperX (not measured there); an engine that returns no words, such as `CANARY`, falls back to character-share timing. `false` never asks. |
| `SUNG_LINES` | `auto` | What happens to sung lines. `auto`: on a request that isolates vocals (`clean_audio=true`, or `clean_audio` left out with `ENABLE_VOCAL_SEPARATION=true`) and is at least `SUNG_LINES_MIN_AUDIO_SEC` long, every sung line is flagged `sung`. With `SUNG_LINES_DROP_BACKGROUND=true`, a sung run in a voice that also speaks in the file is kept as scene singing, a run in a voice that never speaks is dropped as a background song, and the speech and short-run guards keep some unmatched lines as ordinary, unflagged lines. Any other request is left as decoded, with no model loaded. `always`: every sung line is kept and flagged, on any request. `never`: off. A request can name its own with `sung_lines=`. Measured on eight titles against human subtitles: 88% of sung lines found; with the drop on, 99% of scene singing kept, 62% of background-song lines dropped and 0.2% of spoken lines lost on those titles, but most songs dropped on held-out musicals ([docs/TUNING.md](TUNING.md#sung-lines-sung_lines)). It uses two small models ([NOTICE.md](../NOTICE.md)): a sound tagger (21 MB), needed by `auto` and `always`, and a voice model (26 MB), needed only to drop background songs (`SUNG_LINES_DROP_BACKGROUND`). They are downloaded at startup when every request would use them: the tagger under `SUNG_LINES=always` or under `auto` on a server with `ENABLE_VOCAL_SEPARATION=true`, and the voice model there too when the drop is on; otherwise each is downloaded by the first request that needs it. If a download fails, that request's lines are returned as decoded, and requests in the next 10 minutes go without the model before it is tried again. |
| `SUNG_LINES_MARKS` | `true` | Write a segment flagged `sung` between music notes in SRT, VTT, TXT and TSV output (`♪ La la la ♪`), as subtitles mark lyrics; every cue split from the segment gets its own pair, and a sung and a spoken line never share a cue. The JSON answer keeps the plain text and the `sung` flag either way. On the eight titles, 84% of the marks were on lines a human subtitle also marks as sung (75% on a children's show whose characters talk in rhythm over music). `false` writes sung lines like any other. |
| `SUNG_LINES_RATIO` | `-0.75` | A segment is sung when the tagger's Singing probability stands at or above this against Speech: log10((singing + 0.001) / (speech + 0.001)). Lower finds more sung lines and flags more spoken ones. Accepted range −3 to 3. |
| `SUNG_LINES_DROP_BACKGROUND` | `false` | Under `auto`, drop sung runs whose voice matches none of the file's dialogue speakers as background songs, and flag matched runs `scene`. Off by default: on held-out musicals the characters' singing voices often didn't match their speaking voices, and the rule dropped their songs (Descendants on an Arc A380: 289 of 311 sung segments dropped, 5 kept); no `SUNG_LINES_MATCH` value kept those songs and still dropped soundtrack ones ([docs/TUNING.md](TUNING.md#sung-lines-sung_lines)). `SUNG_LINES_MATCH`, `SUNG_LINES_KEEP_SPEECH` and `SUNG_LINES_MIN_RUN_SEC` apply only with this on. |
| `SUNG_LINES_MATCH` | `0.35` | A sung run is scene singing when its voice is at least this close (cosine, 0–1) to one of the file's dialogue speakers. Higher drops more background songs, and more scene singing with them. |
| `SUNG_LINES_KEEP_SPEECH` | `0.15` | A segment with at least this Speech probability (0–1) is never dropped: somebody talking over a background song. Measured before the short-run guard below, it halved the spoken lines lost (0.8% to 0.4%) and kept about 9 points more background lines. `1` turns this guard off: every segment of a background run is then dropped. |
| `SUNG_LINES_MIN_RUN_SEC` | `6` | A sung run whose segments last less than this in total (seconds) is never dropped: when its voice matches no speaker it is kept as ordinary lines, unmarked. The wrong drops were short runs, such as a spoken "Aww." over music that the tagger heard as singing. It cut the spoken lines lost from 0.4% to 0.2% and kept 9 more of 353 background lines. `0` turns it off. |
| `SUNG_LINES_MIN_AUDIO_SEC` | `600` | `auto` skips sung-line processing on shorter audio (nothing is decoded again and no model is loaded): a clip has too little dialogue to know the speakers by, and a client that sends a file in pieces gets each piece judged without the others. `0` judges everything. |
| `SUNG_LINES_RECOVER` | `0.1` | Recover sung lines the speech mask hides, on requests `auto` acts on: the sound tagger runs before the decode instead of after it, and every second where it hears singing (Singing at least this, and at `SUNG_LINES_RATIO` or more against Speech) is decoded although the speech VAD left it out. Silero reads much singing on a vocal stem as non-speech, so whole songs never reached the decoder. Measured on a test host's CPU: with INTEL-WHISPER a children's show got 33 more of its 107 sung cues without losing spoken lines, and two other titles were unchanged or within a few cues; with FASTER-WHISPER the same show got 16 more sung and 22 more spoken cues, and a title with soundtrack songs stayed within run-to-run variation. With INTEL-WHISPER decodes took 1–6% longer. On an Arc A380, across seven titles with songs, it kept 121 of 161 scene-sung cues against 85 and 4180 spoken cues against 4164, with 2 more cues where the human subtitle has nothing. The tagger's pass before the decode took 356 s, about 7% of the eight titles' 79 min, but it moves work the sung rule did anyway, and the total time didn't rise (60.6 against 67.8 min) ([docs/TUNING.md](TUNING.md#recovering-sung-lines-the-speech-mask-hides-sung_lines_recover)). INTEL-WHISPER and FASTER-WHISPER only, and only where the speech VAD masks the audio; requests decoded by speech region (no language given, or translations) are not affected. `0` turns it off. |
| `SUNG_LINES_RECOVER_SPEECH` | `0.3` | Recover dialogue the speech mask hides, on the same requests as `SUNG_LINES_RECOVER`. Every stretch of at least a second where the sound tagger hears Speech at least this on the mix, widened by 0.5 s each side, is decoded although the speech VAD left it out. Silero on the vocal stem drops shouted and long quiet talk ([#136](https://github.com/mandopatriot/HolyWhisper/issues/136)). Measured on a test host's CPU with FASTER-WHISPER and isolation on. In 10 Cloverfield Lane a shouted scene kept 25 of 30 lines against 3 and a second one 4 of 5 against 1, and a quiet Spanish stretch in Apocalypse Z kept 24 of 29 against 5. On ten English titles spoken lines kept went from 5460 to 5676 of 6136 and lines over silence from 77 to 79, while sung lines kept fell from 147 to 140 of 254. On five of them WER went from 0.148 to 0.135 and cues in lowercase streams from 260 to 123, with 4% more time. The widening also brings back background shouts the human subtitles leave out, and in a crowd scene a few recovered lines can start 5–8 s early. INTEL-WHISPER and FASTER-WHISPER only, and only where the speech VAD masks the audio. Requests decoded by speech region (no language given, or translations) are not affected. `0` turns it off. |
| `SUNG_LINES_TAGGER_STEP_SEC` | `1.0` | How often the sound tagger reads a 2 s window: `1.0` or `0.5` seconds. At `1.0` the tagger takes about 2 minutes per hour of audio on two CPU cores and the rule kept 573 of 582 scene-singing lines (98%); at `0.5` it takes about 4 minutes and kept 579 (99.5%), both measured with `SUNG_LINES_MIN_RUN_SEC=0`. Any other value is `1.0`. |
| **Optimization** | | |
| `OV_PERFORMANCE_HINT` | `LATENCY` | OpenVINO scheduling hint (Latency/Throughput). |
| `OV_CACHE_DIR` | `./model_cache` | Persistent directory for downloaded models and compiled hardware blobs. |
| **Parallelism** | | |
| `ASR_THREADS` | `4` | CPU core allocation for inference (Auto-capped by hardware). |
| `ASR_PREPROCESS_THREADS` | `4` | CPU core allocation for UVR/ONNX (Auto-capped by hardware). |
| **SSD Protection** | | |
| `WHISPER_TEMP_DIR` | `/tmp/whisper` | Redirects transient I/O (uploads, WAVs, stems) to this path. Unset, it's `<system temp>/whisper` (`/tmp/whisper` on Linux), never the bare system temp, since client paths are refused inside it. |
| `PUID` | `65534` | The user the service runs as. Started as root (the default), the entrypoint gives `/app/data`, `/app/model_cache`, `/app/.cache`, `/tmp/whisper` and `/tmp/numba-cache` to `PUID:PGID` when anything in them isn't already theirs and writable (never following a symlink), adds the groups of `/dev/dri` and `/dev/accel` nodes, then drops to that user with no capabilities and no-new-privs. A container started with `user:` as a non-root user ignores it. |
| `PGID` | `PUID` | The service's group, with `PUID`. |
| `HOLYWHISPER_EXTRA_GIDS` | (empty) | More supplementary groups for the service, as numeric GIDs separated by commas. GID 0 is never added from a device node, only from here. |
| `WHISPER_TEMP_MIN_FREE_MB` | `256` | Free space the RAM-disk keeps; a file that needs more (its estimate × 1.5) goes to disk. |
| **Preprocessing** | | |
| `ENABLE_VOCAL_SEPARATION` | `true` in the GPU images, `false` in `cpu` | UVR background removal. On clean test speech it gains nothing: measured on an RTX 5090 as 76% slower (RTF 0.063 -> 0.110), with no gain on clean speech and 1.7 points lost on harder audio. On for the GPU images because films carry music and effects under the dialogue. |
| `UVR_CHUNK_DURATION` | `600` | Chunk duration in seconds for UVR separation (0 to disable). |
| `UVR_MDX_BATCH_SIZE` | `1` | Overlapping windows per separation model call (whole number, 1–16). audio-separator itself never batches, so above 1 the server's own demix loop stacks the windows; the stem is the same up to float rounding. Leave at 1: on an Intel Arc A380, batching was slower. Isolating a 37-minute episode took 157 s at 1, 307 s at 4 (about 2x), and 217 s at 4 with a static shape (about 1.4x). To try batching on an OpenVINO GPU, fix the shape with `UVR_OPENVINO_OPTIONS=reshape_input=input[N,4,3072,256]`, where N is the batch size (shape for the default UVR-MDX-NET-Inst_HQ_3; other models differ); without it the GPU plugin compiles for a dynamic batch axis and runs much slower. |
| `UVR_MDX_OVERLAP` | `0.1` | Overlap between separation segments (0.05–0.75). audio-separator's own default is 0.25; 0.1 means fewer model calls (about 15% less isolation time on an Arc A380, 18% on a CPU) with equal or better accuracy in our tests. Raise it if seams are heard. |
| `UVR_OPENVINO_PRECISION` | *(device default)* | OpenVINO precision for separation: `FP16`, `FP32` or `ACCURACY`. Empty leaves OpenVINO's default for the device. |
| `UVR_OPENVINO_OPTIONS` | *(empty)* | Extra OpenVINO execution-provider options for separation, `key=value` pairs separated by `;`, for measurement (e.g. `num_streams=2`). `device_type`, `cache_dir` and `precision` are refused (precision has its own setting); rejected entries are logged. |
| `UVR_FULL_BAND` | `false` | Isolate vocals from the request's original media (44.1 kHz stereo), when it has some (a container upload, or a mapped `local_path` or `video_file`), instead of the 16 kHz mono WAV. It keeps more of every voice: in our tests that helped where the subtitles include songs, but added background lyrics and non-dialogue speech elsewhere, with dialogue accuracy about equal. Raw-PCM uploads always use the 16 kHz path. |
| `ENABLE_LD_PREPROCESSING` | `true` | Toggles UVR background removal engine for language detection. |
| `LD_VAD_THRESHOLD` | `0.3` | Aggressiveness of VAD during language identification (0.0 to 1.0). |
| `SMART_SAMPLING_SEARCH` | `false` | Enables localized entropy-based signal searching in sparse audio. |
| `MAX_CUDA_UNITS` | `1` | Max NVIDIA GPUs to utilize (supports `ALL`, `AUTO`). |
| `MAX_GPU_UNITS` | `1` | Max Intel GPUs to utilize (supports `ALL`, `AUTO`). |
| `MAX_NPU_UNITS` | `1` | Max Intel NPUs to utilize (supports `ALL`, `AUTO`). |
| `MAX_CPU_UNITS` | `1` | Max concurrent CPU scheduler units (supports `ALL`, `AUTO`). Caps CPU fallbacks, including AMD hosts. |
| `FFMPEG_HWACCEL` | `none` | FFmpeg hardware acceleration target (`cuda`, `vaapi`, `qsv`). |
| `FFMPEG_FILTER` | `dynaudnorm` | Normalization filter: `dynaudnorm` (Standard) or `loudnorm` (Broadcast). |
| **Segment-First Decoding** | | |
| `ASR_SEGMENT_FIRST` | `true` | Detect the language of each speech region before decoding, group regions into runs of one language, and decode each language in its own call, one clip per region, instead of in fixed 30-second blocks. FASTER-WHISPER only; applies to auto-detected requests and to every translation (its output is English whatever was spoken, so a named language there is the main audio, not a constraint), and not to a transcription in a language the caller named. A decode window is the unit of language commitment, so this is what lets the language follow a switch faster than 30s. Measured on the 20-minute long-form fixture: wrong-language windows 67/118 -> **0/118**, hallucinated text in silence 11/25 -> 0/25. The cost depends on the device: decoding the fixture directly, clips took RTF 0.044 to 0.086 (~1.95x) on an RTX 3080; through the service the same card measured 1.5x, an RTX 5090 was *faster* (silence is never decoded), and a CPU pays ~2.3x. |
| `ASR_SEGMENT_LANGUAGES` | `true` | Report a language per segment rather than only per file. The per-region detection behind it always runs with `ASR_SEGMENT_FIRST` -- it is what groups regions into runs of one language -- so this switch changes only what the response reports, not the cost. |
| `ASR_FORCE_TRANSCRIPTION` | `false` | Force transcription: one subtitle in the file's language for a film that switches. Runs in the file's language (the one you named, or the detected one) are transcribed; every run in another language is **translated into English** -- the only target Whisper translates to -- so a Romanian film with Turkish scenes comes back as Romanian dialogue plus English for the Turkish, instead of the Turkish decoded under the Romanian token into noise. Off by default because it changes what a plain transcription returns; a transcription that names its language follows the switches when this is on. Per request: `force_transcription=true` (or `false`, to override a deployment default). |
| `SEGMENT_SPLIT_MIN_SILENCE_MS` | `250` | Silence needed to end a speech region during the clip scan. Separate from the decode VAD: this decides where the language may change, not what gets transcribed. |
| `SEGMENT_SPLIT_PAD_MS` | `200` | Padding added to each side of a region, so a clip boundary never clips a word. |
| `SEGMENT_FIRST_MIN_REGIONS` | `2` | Regions a file needs before clipping is worth it. One region commits to one language whatever is done to it. |
| `SEGMENT_RUN_MIN_SWITCH_SEC` | `3.0` | Speech a block in another language must hold, confidently detected, before it becomes its own decode run. Language detection on a single ~1s line is wrong about one time in five on real film; a run of several seconds is not. Shorter blocks are absorbed into the run around them. Returning to the language that holds most of the file needs no evidence. Each language is then decoded in one call, told its language outright, one clip per speech region. |
| `SEGMENT_RUN_MIN_SWITCH_SHARE` | `0.2` | On a short clip the bar above is the lesser of the seconds and this share of the labelled speech: half of a five-second file is not a slip, and the six code-switched fixtures are exactly that shape. Only reaches files with under 15 s of speech. |
| `SEGMENT_CLIP_MERGE_GAP_SEC` | `0.3` | Rejoin regions split by a pause shorter than this. Silero splits at breaths inside an utterance, and those sub-second fragments are where language detection is least reliable. Raising it past ~0.4s starts merging genuinely different languages into one clip. |
| **Security & Access Control** | | |
| `API_KEY` / `WHISPER_API_KEY` | *(empty)* | Optional API key to authenticate transcription, language-ID, and telemetry API routes. |
| `ADMIN_API_KEY` | *(empty)* | Distinct admin API key for `/system/settings`, log downloads, and telemetry purge. Must be set explicitly; does not fall back to `API_KEY`. |
| `CORS_ORIGINS` | *(empty)* | Comma-separated list of allowed CORS origins (e.g. `http://localhost:3000`). |
| `CORS_ALLOW_ALL` | `false` | Enables wildcard CORS (`*`). Defaults to `false` for cross-origin security. |
| `ALLOWED_MODELS` | *(empty)* | Comma-separated list of additional allowed Hugging Face models for dynamic runtime loading. |
| **Crash reporting (opt-in)** | | |
| `SENTRY_DSN` | *(unset)* | Your own Sentry project's DSN. Off by default in this build: unset, nothing is sent, sentry-sdk isn't loaded and the dashboard switch is locked. Set, crashes, dashboard JS errors and a fixed catalog of product events are reported, with media paths, file names, `key=value` secrets and client IPs redacted from messages, exception values, breadcrumbs, tags and the request URL. Stack frames keep the service's own source file names ([docs/OBSERVABILITY.md](OBSERVABILITY.md)). |
| `SENTRY_ENABLED` | *(unset)* | `false` turns reporting off even with `SENTRY_DSN` set, and locks the dashboard switch. Unset with `SENTRY_DSN` set, the dashboard's switch turns reporting on or off, and the choice is saved in the data directory (`sentry_preference.json`). Without `SENTRY_DSN`, `true` changes nothing. |
| `SENTRY_ENVIRONMENT` | `production` | Sentry environment tag. Only with `SENTRY_DSN`. |
| `SENTRY_TRACES_SAMPLE_RATE` | `0.0` | Performance-tracing sample rate, 0–1. Only with `SENTRY_DSN`. |
| `SENTRY_PROFILES_SAMPLE_RATE` | `0.0` | Profile session sample rate, 0–1. Only with `SENTRY_DSN`. |

### 📦 Which Image Should I Pick?

Match the image to the hardware you have. **No image ships model weights** -- they download
on first start into `./model_cache`.

| Your hardware | Use this image |
| :--- | :--- |
| No GPU | **`cpu`** |
| Intel iGPU / Arc / NPU | **`intel`** |
| NVIDIA GPU | **`nvidia`** |
| NVIDIA GPU + you need **speaker diarization** | **`nvidia-whisperx`** |
| NVIDIA GPU **and** an Intel iGPU in the same box | **`nvidia-intel`** |
| AMD Radeon | not supported for now: **`cpu`** |

One extra image exists only if you want to run the **openai-whisper** engine *on an Intel GPU*;
most people don't need it. **NVIDIA** gets GPU transcription with the default engine, and
**Intel** with `ASR_ENGINE=INTEL-WHISPER`. HolyWhisper ships no AMD (ROCm) image: no AMD host
has been available to validate one, so AMD GPUs run the `cpu` image for now.

| Special case | Use this image |
| :--- | :--- |
| openai-whisper on an Intel GPU | **`intel-xpu`** |

#### Capability Matrix

Sizes are uncompressed on disk; the registry reports a smaller compressed number.

| Image | Size | Transcription runs on | Vocal isolation (UVR) runs on | Engines available | Speaker diarization |
| :--- | ---: | :--- | :--- | :--- | :---: |
| **`cpu`** | 4.9 GB | CPU | CPU | Faster-Whisper, OpenAI-Whisper | — |
| **`intel`** | 5.2 GB | **Intel GPU** (OpenVINO); CPU fallback on NPU | **Intel GPU / NPU** (OpenVINO) | + Intel-Whisper | — |
| **`intel-xpu`** | 11.2 GB | **Intel GPU** (OpenVINO); CPU fallback on NPU | **Intel GPU / NPU** (OpenVINO) | + Intel-Whisper<br>OpenAI-Whisper also on **Intel GPU** **Requires Intel Arc (Alchemist) or newer** -- torch's XPU backend does not execute Whisper on older iGPUs (verified: UHD Graphics selects XPU but fails with a Level Zero error even for the `tiny` model). | — |
| **`nvidia`** | 17.5 GB | **NVIDIA GPU** (CUDA) | **NVIDIA GPU** (CUDA) | Faster-Whisper, OpenAI-Whisper | — |
| **`full`** | ~29.8 GB | **NVIDIA GPU** *and* **Intel GPU** (CUDA / OpenVINO); CPU fallback on NPU | either GPU or the Intel NPU | Faster-Whisper, Intel-Whisper, OpenAI-Whisper, WhisperX | ✅ |
| **`nvidia-whisperx`** | ~18.4 GB | **NVIDIA GPU** (CUDA) | **NVIDIA GPU** (CUDA) | + WhisperX | ✅ |
| **`nvidia-intel`** | 17.9 GB | **NVIDIA GPU** *and* **Intel GPU** at the same time | either GPU | Faster-Whisper, Intel-Whisper, OpenAI-Whisper | — |

> **On the rows that name two ASR accelerators.** `full` and `nvidia-intel` can drive an
> NVIDIA and an Intel unit for ASR in the same deployment, but not by default: `ASR_ENGINE=AUTO`
> resolves to a single engine on every host, so one accelerator serves ASR unless
> `HYBRID_ENGINES=true` is set (and an explicit `ASR_ENGINE` overrides hybrid entirely).

**Speaker diarization** needs WhisperX, which ships in **`full`** and in `nvidia-whisperx`.

**Prefer the purpose-built target for your hardware.** `nvidia-whisperx` is the supported
choice for diarization on an NVIDIA host: same capability, ~11 GB smaller. `full` exists for
one case -- a host whose hardware is not known ahead of time, or one image serving a mixed
fleet -- because it carries every shipped vendor's ONNX Runtime (CPU, NVIDIA, Intel) so
`ASR_ENGINE`/`ASR_DEVICE` are the only things to change. That is also why `full` claims the
unsuffixed `latest` tag: a bare `docker pull` should work on an unknown host rather than be
the smallest image for the most likely one.

---

### ⚙️ ASR Backend Engines (ASR_ENGINE)

The service supports multiple ASR backend engines to run inference. You can configure this using the `ASR_ENGINE` environment variable. The following options are available:

- **`AUTO`** (default): Always resolves to **`FASTER-WHISPER`**, on every host. The engine no longer varies with the accelerators present, so the same deployment decodes identically across the fleet. Hardware still selects which *unit* the task runs on, in the order `CUDA` -> `AMD` -> `Intel GPU` -> `Intel NPU` -> `CPU`; when the chosen unit is one CTranslate2 cannot drive (AMD, Intel GPU/NPU), ASR reports and runs on the CPU while that unit stays available for vocal isolation. To use an accelerator-specific engine, ask for it explicitly.
  - On every device, including an Intel GPU, AUTO picks `FASTER-WHISPER`; set `INTEL-WHISPER` to decode on the Intel GPU. An Intel NPU stays free for vocal isolation.
  - An explicit `ASR_DEVICE` constrains this choice. For example,
    `ASR_DEVICE=CPU` always resolves `AUTO` to `FASTER-WHISPER`, even when
    Intel hardware is visible to the container.
- **`FASTER-WHISPER`**: Uses the CTranslate2 engine, and is what `AUTO` resolves to everywhere. Extremely fast with a low memory footprint on NVIDIA CUDA and CPU. CTranslate2 has no ROCm or OpenVINO backend, so on AMD or Intel hosts it decodes on the CPU -- the startup banner says so rather than naming a device it cannot address.
- **`INTEL-WHISPER`**: Uses the OpenVINO-based Intel Whisper engine (`IntelWhisperEngine`) on Intel Integrated/Arc GPUs, and is **the only engine that accelerates ASR on Intel** -- set `ASR_ENGINE=INTEL-WHISPER` to use it, as `AUTO` will not select it for you. Intel NPU is a vocal-isolation target, not an ASR target. On a host with no Intel GPU or NPU, and on a CPU unit of any host, `ASR_ENGINE=INTEL-WHISPER` decodes with `FASTER-WHISPER` instead, and says so in the log: OpenVINO on the CPU cannot be selected. The engine itself runs on a CPU only as the fallback of an NPU unit that cannot execute the model. Word-level timestamps are opt-in on this engine (`INTEL_WORD_TIMESTAMPS=true`); without it, `word_timestamps=true` returns segment timings only and logs a warning once.
- **`OPENAI-WHISPER`**: Uses the reference OpenAI Whisper Python backend.
- **`WHISPERX`**: Uses the WhisperX backend, supporting batch inference.
- **`PARAKEET`** / **`CANARY`** (opt-in): NVIDIA NeMo models -- Parakeet-TDT-0.6B-v3 and Canary-1B-v2 -- run through [onnx-asr](https://github.com/istupakov/onnx-asr) on the ONNX Runtime build every image already ships. Both cover **25 European languages** (bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk); the optional `NEMO_MODEL=nemo-parakeet-tdt-0.6b-v2` covers English only, and routing follows the selected model's set. Neither has a language-identification head, so each engine carries a **Whisper companion** (`ASR_MODEL`, on Faster-Whisper) that:
  - answers every language detection -- `/detect-language`, gap filling and per-region detection behave exactly as on `FASTER-WHISPER`;
  - transcribes every language outside the 25, and every request whose language could not be determined;
  - translates for Parakeet, which has no translation. Canary translates its 25 languages to English natively.

  The routing is per decode call and logged as `[NeMo] route=nemo|whisper reason=...`. Parakeet is a transducer: much faster than Whisper and structurally free of Whisper's decoder loops; its token timings become word timestamps. Canary is an encoder-decoder with no timings in onnx-asr, so its lines are timed from the chunk they came from (approximate), one per sentence and at most 84 characters. Runs on CUDA and on an Intel GPU (OpenVINO execution provider); NPU and AMD units run it on the CPU. **Not the default**, and not a drop-in for Bazarr on multilingual libraries -- see [docs/ASR_ENGINE_EVALUATION.md](ASR_ENGINE_EVALUATION.md) for why, and for the measurements.

When `ASR_ENGINE` is set explicitly, unsupported values are rejected at startup with a clear validation error.

---

## 📜 Full `docker-compose.yml` Example

For an exhaustive deployment featuring all optimization toggles and hardware passthrough options:

```yaml
services:
  whisper-pro-asr:
    image: ghcr.io/mandopatriot/holywhisper:latest
    container_name: whisper-pro-asr
    restart: unless-stopped
    ports:
      - "9000:9000" # set API_KEY and ADMIN_API_KEY when reachable from other machines
 
    # --- [HARDWARE ACCELERATION] ---
    # The application performs automated detection of both Intel and NVIDIA hardware.
    # To enable hardware passthrough, uncomment the appropriate sections below.
 
    # 1. Intel Silicon (iGPU / NPU) - Used for Preprocessing
    # Linux Intel hosts:
    # devices:
    #   - /dev/dri:/dev/dri # Integrated GPU / Arc (all render nodes)
    #   - /dev/accel:/dev/accel # Meteor/Lunar Lake NPU (all accel nodes)
    # Windows 11 / WSL2 Intel hosts:
    #   - /dev/dxg:/dev/dxg # WSL GPU bridge
    #   - /dev/dri:/dev/dri # Optional if WSL exposes DRM render nodes
    #   - /dev/accel:/dev/accel # Optional if WSL exposes Intel NPU accel nodes
 
    # 2. NVIDIA Silicon (CUDA)
    # Note: Requires NVIDIA Container Toolkit on the HOST for driver passthrough.
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           count: 1
    #           capabilities: [gpu]
 
    environment:
      - DEBUG=false
      # Reachable from other machines? Set both, in .env.
      - API_KEY=${API_KEY:-}
      - ADMIN_API_KEY=${ADMIN_API_KEY:-}
 
      # --- [ENGINE CONFIGURATION] ---
      # Hardware Target: AUTO (Automated detection), CUDA (NVIDIA), GPU (Intel GPU), NPU (Intel NPU), CPU
      # - ASR_DEVICE=AUTO  # each image sets it; uncomment to override
      # Computation Precision: AUTO, int8, float16 (default: AUTO)
      - ASR_COMPUTE_TYPE=AUTO
      # Model Weight Source (Faster-Whisper ID or local path). Empty: large-v3, or
      # large-v3-turbo when FASTER-WHISPER runs on the CPU.
      - ASR_MODEL=
 
      # AUTO always resolves to FASTER-WHISPER, on every host. Hardware detection is a
      # separate decision: it selects the execution UNIT (CUDA > AMD > Intel GPU > NPU >
      # CPU), not the engine. An explicit ASR_DEVICE constrains which unit is chosen.
      # PARAKEET / CANARY: NVIDIA NeMo models for 25 European languages, with ASR_MODEL as
      # their Whisper companion for language detection and every other language.
      # - ASR_ENGINE=INTEL-WHISPER  # each image sets it; uncomment to override
      # NeMo engines only (see the Configuration Reference).
      - NEMO_MODEL=
      - NEMO_QUANTIZATION=AUTO
      - NEMO_MAX_CHUNK_SEC=20
      - NEMO_BATCH_SIZE=4
      - NEMO_COMPANION_DEVICE=AUTO
      - NEMO_GPU_MEM_LIMIT_MB=0
      - INTEL_ASR_CHUNK_DURATION=300
      # - INTEL_WORD_TIMESTAMPS=true  # each image sets it; uncomment to override
      - INTEL_WORD_LEAD_SEC=${INTEL_WORD_LEAD_SEC:-}  # empty: each model its own lead (large-v3 0.17 s, turbo 0.08 s)
      - INTEL_KEEP_DRIFTED_GRID_WORDS=false
      - INTEL_WORKER_GPU_MEM_LIMIT_MB=
      - INTEL_WORKER_GPU_MEM_HEADROOM_MB=284
      - INTEL_WORKER_RECYCLE_REQUESTS=50
      - INTEL_MAX_NEW_TOKENS_EN=
      - INTEL_MAX_NEW_TOKENS=448
      - INTEL_SEGMENT_TIMING=true
      # Sung lines: on isolated requests keep what characters sing, drop soundtrack songs.
      - SUNG_LINES=auto
      - SUNG_LINES_MARKS=true
      # --- [INFERENCE PARAMETERS] ---
      # Generation Search Breadth (Higher = more accurate, lower = faster)
      - ASR_BEAM_SIZE=5
      # Parallel segment batching (1 is recommended for single-GPU/NPU stability)
      - ASR_BATCH_SIZE=1
 
      # --- [PREPROCESSING (UVR / MDX-NET)] ---
      # Target Device: AUTO, CPU, CUDA (NVIDIA), GPU (Intel), NPU (Intel)
      - ASR_PREPROCESS_DEVICE=AUTO
      # Isolation Model Filename
      - VOCAL_SEPARATION_MODEL=UVR-MDX-NET-Inst_HQ_3.onnx
      # Vocal Separation Logic Toggles
      # Each image sets ENABLE_VOCAL_SEPARATION (on for GPU, off for cpu); set it here to override.
      - ENABLE_LD_PREPROCESSING=true
      - LD_VAD_THRESHOLD=0.3
      - LD_MIN_CONFIDENCE=0.8
      - SMART_SAMPLING_SEARCH=false
 
      # --- [RESOURCE ALLOCATION] ---
      # Core limit for Whisper ASR logic
      - ASR_THREADS=4
      # Core limit for Preprocessing (ONNX Runtime)
      - ASR_PREPROCESS_THREADS=4
      # Core limit for Media Normalization (0 = auto-detect system-wide)
      - FFMPEG_THREADS=4
      # Max number of physical accelerators to use (default: 1)
      - MAX_GPU_UNITS=1    # per vendor: MAX_CUDA_UNITS, MAX_GPU_UNITS, MAX_NPU_UNITS, MAX_CPU_UNITS

      # --- [SSD WRITE PROTECTION] ---
      - WHISPER_TEMP_DIR=/tmp/whisper

    tmpfs:
      - /tmp/whisper:size=2G,mode=1777

    volumes:
      # Persistent cache for AI models and pre-compiled hardware binaries (NPU)
      - ./model_cache:/app/model_cache
      # Persistent storage for task history, settings, telemetry and logs
      - ./data:/app/data
      # Recommended: Map your media volumes to enable instant (0-copy) local processing
      # The service will prioritize reading these files directly over network uploads.
      - /path/to/my/media:/media
      - /mnt/nas/tv:/tv
      - /mnt/nas/movies:/movies
```

---

## API Reference

Comprehensive Swagger documentation is hosted at **`/docs`**.

### 1. Identify Language

**POST** `/detect-language`  
Performs multi-zone analysis to identify source language metadata. Returns full language names (e.g., "English") for Bazarr compatibility.

### 2. Transcribe Media

**POST** `/asr`  
**POST** `/v1/audio/transcriptions`  
Main entry point for generating subtitles with optional speaker diarization.

- **Formats**: `srt` (default), `vtt`, `txt`, `tsv`, `json` (with segments).
- **Diarization**: Add `diarize=true` to enable speaker identification (requires `DIARIZATION_HF_TOKEN` or request `hf_token`).
- **ASR Tuning**: `initial_prompt`, `vad_filter`, `word_timestamps` for fine-grained control.
- **Subtitle Layout**: `max_line_width` and `max_line_count` for custom subtitle formatting.
- **Word Highlighting**: `subtitle_highlight_words=true` highlights the active spoken word in SRT/VTT output.
- **Plex AI Tagging**: Subtitle files are named `<source>.<language>-ai.<ext>` so Plex displays them as `<Language> (AI)` for all languages.
- **Optimization**: Prioritizes local file access if the path exists (via volume mapping), otherwise accepts file uploads.

### 3. Service Analytics & Dashboard

**GET** `/status`  
Health-check endpoint returning model metadata, hardware status, and versioning information.

**GET** `/dashboard` (or **GET** `/` via Browser)  
Interactive Material Design interface for real-time monitoring of task progress, hardware utilization, and application memory.

**GET** `/analytics` (or **GET** `/analytics` via Browser)  
Cumulative and daily analytics dashboard with interactive charts, providing categorized breakdowns of task counts, durations, and usage patterns by endpoint (/asr, /detect-language, /v1/audio/...).

**GET/POST** `/settings`  
View or dynamically update service configuration (model, device, telemetry retention) at runtime without container restart.

---

## 📺 Bazarr Configuration

To use this service with **Bazarr**:

1. **Provider**: Choose **Whisper** (or `whisper-asr-webservice`).
2. **Endpoint**: `http://<YOUR_DOCKER_IP>:9000`
3. **Timeouts**: Should be set very high (54000) for long movies
4. **Pass video filename to Whisper**: Should be enabled for volume mapping to work correctly
5. **Volume Mapping (Highly Recommended)**:

- Ensure your Bazarr and Whisper-Pro-ASR containers share the same media paths (e.g., both map `/tv` to the same actual folder).
- When configured this way, Bazarr sends the *file path* to Whisper. Whisper Pro checks if it can read that path locally. If yes, it uses the mapped file directly and skips upload materialization.
- If paths don't match, Whisper Pro automatically falls back to handling the full file upload from Bazarr.

---

## Performance Notes

- **Golden Configuration**: We recommend **Large-V3** with **Batch=1** and **Beam=5** for the majority of CPU/GPU workloads.
- **VRAM/RAM Requirements**: Ensure at least **16GB of System RAM** when running both Vocal Isolation and Large-V3.

---

## 🛠 Project Structure

See the full annotated source tree in [Technical Architecture](ARCHITECTURE.md#-project-structure).
