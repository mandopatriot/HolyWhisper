# Technical Architecture

Whisper Pro ASR implements a **Heterogeneous Model Pool** architecture designed to extract maximum performance from modern hybrid silicon (Intel Meteor Lake, NVIDIA RTX, AMD Radeon), with integrated speaker diarization and configurable model lifecycle management.

## Concurrency Priority Policy

The architecture is concurrency-first: deadlock/livelock safety and bounded progress are treated as hard requirements.

- Throughput optimizations cannot weaken lock-safety or liveness guarantees.
- Priority/preemption pathways use indefinite waiting semantics under saturation; queued work must wait instead of failing on scheduler timeout.
- Scheduler changes must preserve documented lock-order constraints and be validated with liveness regression tests.

## 🧬 Module Ecosystem

### Core Runtime Modules (`modules/core/`)

All core runtime modules are consolidated under `modules/core/` for improved organization and import clarity:

| Component | Responsibility |
| :--- | :--- |
| `modules/core/bootstrap.py` | Hardware path patching and library redirection. Ensures correct hardware-optimized libraries are injected into `sys.path` before any AI modules are imported. |
| `modules/core/config.py` | Centralized hardware detection (CUDA/NPU/iGPU), unit pool initialization, and feature flags (`DIARIZATION_HF_TOKEN`, `MODEL_IDLE_TIMEOUT`, `INITIAL_PROMPT`). |
| `modules/core/logging_setup.py` | Orchestrates hardware banners and thread-local context filtering. |
| `modules/core/constants.py` | Static constants such as `HALLUCINATION_PHRASES` used across the codebase. |
| `modules/core/utils.py` | Managed FFmpeg normalization, **16kHz WAV Standardization**, subtitle generation with `wrap_text()` layout control, speaker label formatting, and cross-platform utilities. |
| `modules/core/subtitles.py` | Subtitle format generation (SRT, VTT, TSV, TXT) with text wrapping, speaker labels, and layout customization. |
| `modules/core/subtitle_layout.py` | Default SRT/VTT cue layout for `/asr` requests without `max_line_width`: professional-rule targets: 2 balanced lines of 42, phrase-aware breaks, word-timed splits when words are available, cues targeting 1–5 s and ≤20 cps as cue spacing allows, 84 ms gaps (settings in `config_subtitles.py`). |

### Application Modules

| Component | Responsibility |
| :--- | :--- |
| `modules/inference/` | Inference stack grouped by concern: `runtime/` (`model_manager`, `concurrency`, segment consumption), `scheduler/` (nesting-safe locking via non-locking "_direct" sub-stage entry points, state/order/task helpers), `pipeline/` (`preprocessing/` package with orchestrator in `__init__.py` plus `helpers.py`, `provider.py`, `execution.py`, alongside `vad`, `language_detection`, `diarization`, `post_processing`), and `engines/` (`base`, `engine_factory`, `faster_whisper_engine`, `openai_whisper_engine`, `whisperx_engine`, `intel_engine` with `intel_words`, and the `nemo_*` modules behind `PARAKEET`/`CANARY`). |
| `modules/api/` | FastAPI application layer grouped by concern: `routes/` (`asr`, `detect`, `system`) and `support/` (`request_utils`, `upload_extraction`, `local_path`, `security`) for shared request/materialization/path-approval/security logic. |
| `modules/monitoring/` | `dashboard` & `dashboard_ui` (Material Design UI renderer loading manifest-ordered modules from `templates/dashboard_js_files.txt`), `analytics_ui` (analytics dashboard loaded from `templates/analytics_js_files.txt`), `telemetry` & `telemetry_manager` (persistent telemetry history), `history_manager` (task history with dual-tier storage), and `metrics_discovery` (hardware metrics). |

### 🧩 Hardware Compatibility Matrix

| Pipeline Stage | CPU (Generic) | NVIDIA (CUDA) | AMD (ROCm/DirectML) | Intel iGPU / Arc | Intel NPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Media Standardization** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Vocal Isolation (UVR)** | ✅ | ✅ | ❔ (ONNX ROCm on native Linux `/dev/kfd`; DirectML on Windows host only — not inside Linux Docker/WSL2) | ✅ (OpenVINO) | ✅ (OpenVINO) |
| **VAD Verification** | ✅ | ✅ | ❔ | ✅ | ✅ |
| **Whisper ASR Inference** | ✅ | ✅ | ⚠️ (CPU Fallback) | ✅ *with `ASR_ENGINE=INTEL-WHISPER`; otherwise CPU* | ⚠️ (CPU Fallback) |
| **Speaker Diarization** | ✅ | ✅ | ❔ | ✅ | ✅ |

✅ measured on real hardware &nbsp;·&nbsp; ⚠️ works, but on CPU &nbsp;·&nbsp; ❔ **implemented, never exercised on supported AMD silicon**

The AMD column records what is implemented, not what has been measured -- see the AMD note
in `README.md` and the architecture table in `docs/SETUP.md`, which must stay in step.

---

## 🏎 Processing Pipelines

### Transcription Flow (/asr)

```mermaid
graph TD
    EP["Endpoint Surface: /asr or /v1/audio/..."] --> A["Source Media"]
    A --> STD["Standardization: 16kHz WAV"]
    STD -->|Check| L{"Lang Given?"}
    L -->|No| LD["Optimized Language ID"]
    L -->|Yes| PRE["Preprocessing (UVR)"]
    LD --> PRE
    
    subgraph CORE ["Heterogeneous Engine Pool"]
    PRE -->|16kHz Stereo| C{"Isolation?"}
    C -->|Enabled| D["UVR Separation (Direct, No Re-Lock)"]
    C -->|Disabled| E["Standard Signal"]
    
    D --> VAD{"Single-Pass VAD"}
    VAD -->|Isolated Silent| E
    VAD -->|Isolated Speech| F["Processing Signal"]
    E --> F
    
    F --> G["Faster-Whisper Inference"]
    G -->|Heterogeneous Parallel| H{"Unit Pool"}
    H -->|NVIDIA| I["CUDA Acceleration"]
    H -->|AMD| AMD["ONNX ROCm/DirectML (UVR) + CPU ASR"]
    H -->|Intel| J["OpenVINO/CPU Pipeline"]
    I --> K["Segment Assembly"]
    AMD --> K
    J --> K
    end

    K --> DIAR{"Diarize?"}
    DIAR -->|No| FMT["Format Output"]
    DIAR -->|Yes| ALIGN["WhisperX Alignment"]
    ALIGN --> SPEAK["Speaker Diarization (PyAnnote)"]
    SPEAK --> ASSIGN["Speaker Assignment"]
    ASSIGN --> FMT
    FMT --> OUT["SRT / VTT / JSON / TXT / TSV"]
```

**Speech check** (`modules/inference/pipeline/speech_check.py`, `SPEECH_CHECK`, on by default) runs on the decoded segments before the post-processing filters. A segment whose whole text is a stock phrase Whisper invents over silence ("you", "Thank you.", "I'm sorry.", "Thanks for watching" and so on) is dropped when Silero (at `VAD_THRESHOLD`, unpadded) finds no speech within `SPEECH_CHECK_PAD_SEC` (0.3 s) of it. The VAD pass runs only when such a segment exists. An empty VAD result keeps everything, since it can't be told apart from a VAD failure. Measured on the A380 runs, it removed 13 invented segments and no real line on S01E05. On Cars it removed 24 invented segments and 9 that the measure counts as real: lone "you"s within half a second of a Parakeet word, most likely invented too. Dropping every segment without speech would have cost 64 real lines on Cars, where Silero misses shouts over the score.

**Sung lines** (`modules/inference/pipeline/sung_lines.py`, `SUNG_LINES`, `auto` by default) run next, on the same segments. A sound tagger (`sound_tagger.py`: PANNs MobileNetV2 on the request's audio, in numpy) gives Speech and Singing for every second (`SUNG_LINES_TAGGER_STEP_SEC`), and a segment is sung when Singing stands at `SUNG_LINES_RATIO` or more against Speech. On a request that isolated vocals, `voice_embedder.py` (WeSpeaker ResNet34 through ONNX Runtime, on the CPU) embeds each segment's voice from the stem, and `sung_rule.py` clusters the confidently spoken segments into the file's dialogue speakers (at least 30 s each). Sung segments less than 5 s apart form a run; a run whose mean voice matches a speaker (`SUNG_LINES_MATCH`) is scene singing and is flagged `sung`, and one that matches none is a background song and is dropped, except for segments with clear speech (`SUNG_LINES_KEEP_SPEECH`) and for runs holding less than `SUNG_LINES_MIN_RUN_SEC` of sung segments, which are too short to judge and are kept as ordinary lines. With `SUNG_LINES_RECOVER` above 0 (the default is 0.1, the least Singing level a second needs to be recovered, with Singing also at `SUNG_LINES_RATIO` or more against Speech; 0 turns it off), `sung_lines.prepare` runs the tagger before the decode on the requests `auto` acts on, and the seconds it hears as singing travel in the transcribe call (`extra_speech_regions`, `modules/inference/engines/extra_speech.py`): INTEL-WHISPER joins them to its VAD regions before masking, FASTER-WHISPER to its own VAD's chunks before compacting (through `vad.wrap_patched_vad`, so the VAD module's own re-patching keeps the hook), and a resumed decode keeps them. Only those two engines receive them, and only where their VAD masks the audio: a call with `vad_filter` off, or a FASTER-WHISPER call decoding clips, ignores them. `apply` then reuses the same tags. `auto` acts only on isolated requests of at least `SUNG_LINES_MIN_AUDIO_SEC`; `always` flags sung segments on any request and drops nothing. The two models (`sung_models.py`) are pinned by sha256. Startup provisioning downloads only what every request would use: the tagger under `always`, and both under `auto` with `ENABLE_VOCAL_SEPARATION=true` (the tagger runs on every such request; the voice model on the long ones with sung segments). Otherwise the first request that needs a model downloads and loads it, and a failed download is not retried for 10 minutes. They are unloaded with the engines. A failure in any of this returns the segments as decoded.

**Post-processing filters** (`modules/inference/pipeline/post_processing.py`) run on the assembled segments before any output is formatted. They drop low-confidence segments (below `HALLUCINATION_SILENCE_THRESHOLD`), segments containing a `HALLUCINATION_PHRASES` entry, and decoder loops: a segment whose compression ratio (UTF-8 length over zlib-compressed length) is above `HALLUCINATION_COMPRESSION_RATIO` (default 4.0, `config_loop_guards`). They also collapse a run of `HALLUCINATION_REPETITION_THRESHOLD` (default 3) or more back-to-back segments with the same text, ignoring case and punctuation, to its first segment. Text with no letters or digits (`♪`, `♫`) is compared as written, so different symbols are not one run. Shorter runs stay, so at the default a doubled line (ordinary dialogue) survives, unless the copies share a start: then they are one decode written twice and collapse whatever the threshold. The default SRT/VTT layout (`subtitle_layout`) also drops a cue that repeats the one before it (same speaker) within 0.1 s, which is what a long loop split by character share becomes. Values below 2 count as 2, which collapses doubled lines too. Measured on the A380 runs, 2 of 14 collapsed runs were real repeated shouts ("Customers." ×4, "Harv!" ×3 in Cars); the other 12 were decoder loops. A segment a filter empties, or one with punctuation only (".", "...": no letter, digit or music note), is removed from the result, not kept as an empty cue. The SRT, VTT and TXT writers apply the same rule, a segment's own `text` (word lists alone do not count), so no cue ever has a time and nothing to show. When a result has a `segments` list and none has text, SRT and VTT write their `[No dialogue detected]` placeholder and TXT is empty. The top-level `text` is used only when there is no `segments` list, because by the time a route renders the result, the pipeline has already stored the rendered SRT there.

### Speaker Diarization Pipeline

```mermaid
graph LR
    SEG["Raw Segments"] --> ALIGN["whisperx.align() (in worker process)"]
    ALIGN --> DIAR["DiarizationPipeline (DIARIZATION_HF_TOKEN)"]
    DIAR --> ASSIGN["assign_word_speakers()"]
    ASSIGN --> LABELED["Speaker-Labeled Segments"]
    
    subgraph CACHE ["Model Cache Pools"]
    AP["ALIGN_POOL (per unit)"]
    DP["DIARIZE_POOL (per unit)"]
    end
```

**WhisperX Process Isolation & Packaging**: `whisperx` is not imported in the main service process. WhisperX 3.8.6 hard-pins a torch/torchaudio/torchvision/huggingface-hub stack that is incompatible with the versions the rest of the application uses, and that stack cannot be safely reloaded inside one live interpreter. `whisperx_engine.py` instead calls `whisperx_worker_client.call(...)` / `call_with_generation(...)`, which lazily spawns and owns a dedicated child process (`whisperx_worker.py`, launched via `multiprocessing.get_context("spawn")` against the isolated install at `WHISPERX_LIB_PATH`). Spawn re-imports app `__main__` as `__mp_main__`; `whisper_pro_asr.py` skips FastAPI/torch construction on that path, and `modules` / `modules.inference.engines` package inits stay lazy so importing `whisperx_worker` does not pull the main stack before `_activate_isolated_lib_path()` runs. `diarization.py` talks to alignment/diarization models through this client using opaque handles instead of live Python objects. `ALIGN_POOL`/`DIARIZE_POOL` still track per-unit handles in the main process; the underlying models live in the worker. Load paths that cache handles use `call_with_generation(...)`, which returns `(result, generation)` under the same `_LOCK` so the stamped generation cannot race a mid-load worker respawn. Parent-side access remains serialized under one shared `_LOCK` (a deliberate single-worker design for this isolation layer; concurrent WhisperX across distinct scheduler hardware units is not multiplexed yet). Callers that block beyond `WHISPERX_WORKER_LOCK_WARN_SEC` (default 5s) emit an operational warning identifying the waiting operation (`call`/`generation`/`shutdown`) without changing lock semantics. RPC calls carry a finite deadline of 1800 seconds (`WHISPERX_WORKER_CALL_TIMEOUT_SEC`, default `1800`); set `0` to disable it. The isolated install is pinned with hashes via `requirements/whisperx.lock.txt` (`pip install --require-hashes`), and ships in the `full` and `nvidia-whisperx` targets (`full` is ~29.8 GB uncompressed); every other target (`cpu`, `intel`, `intel-xpu`, `nvidia`, `nvidia-intel`, `amd`, `amd-rocm-torch`) omits this layer entirely. The lock pins a CPU torch, but that copy is **deleted** from the isolated directory at build time so the import falls through to the CUDA torch stack the image already carries via `deps-cuda`/`sys-full` -- WhisperX therefore runs on the GPU, and the ~1.2 GB duplicate does not ship. What stays segregated is the older `transformers`/`huggingface-hub` pair, which is the actual reason for the separate directory. If diarization is invoked on a non-`full` image or when `WHISPERX_LIB_PATH` is absent, `run_diarization()` cleanly falls back to unlabeled segments with an operational notice without raising an exception. Releasing GPU/VRAM for these models (`unload_models()` / idle cleanup) shuts down and respawns the worker rather than just dropping references. A `WhisperXWorkerError` from the client falls back to unlabeled segments rather than failing the whole transcription.

The `full` image size cited for disk planning is ~29.8 GB uncompressed on disk, measured locally with `docker images`; registry transfer sizes may be lower because layers are compressed. On an RPC timeout the worker is shut down, and the next alignment or diarization request respawns it.

### NVIDIA NeMo Engines (PARAKEET / CANARY)

`NemoOnnxEngine` is one engine object per hardware unit, so the scheduler, `MODEL_POOL` and the decode pipeline are unchanged. It holds two models in the same isolated worker:

- the NeMo model, loaded by onnx-asr from `<OV_CACHE_DIR>/nemo/<model>` -- weights the provisioner downloads at the revision pinned in `nemo_catalog`, so onnx-asr only ever loads offline -- on the ONNX Runtime build bootstrap activated for that worker (CUDA EP, OpenVINO EP for an Intel GPU, CPU EP otherwise);
- a Whisper **companion**, a `FasterWhisperEngine` on `ASR_MODEL`, built by the same factory path as `FASTER-WHISPER` (on the unit, or on the CPU with `NEMO_COMPANION_DEVICE=CPU`).

`detect_language()` always goes to the companion, so every detection path behaves as on `FASTER-WHISPER`. `transcribe()` is routed per call by `nemo_routing`: a language outside the model's set, no language at all, or a translation Parakeet cannot do goes to the companion with its arguments untouched; anything else is decoded by the NeMo model. Because `run_decoding` already issues one call per language run with `language=` forced, a code-switched file is split between the two models run by run. The NeMo path honours `clip_timestamps` (so decoding by speech region and `resumable_decode`'s pause/resume work unchanged), splits anything over `NEMO_MAX_CHUNK_SEC` at its quietest frame, and yields segments lazily a batch at a time. A batch that exhausts device memory is retried chunk by chunk on the same device; any other accelerator failure moves the engine to the CPU, which it then reports.

NeMo workers are keyed per ONNX Runtime family (`PARAKEET-CUDA`, `PARAKEET-INTEL`, `PARAKEET-CPU`, `engine_registry.worker_key`) rather than per engine: a process can import only one vendor's ONNX Runtime, and units load lazily, so a shared worker would let whichever unit arrived first choose the runtime for all of them. The scheduler's `unit_choice` prefers the fastest idle drivable unit (`AUTO_DEVICE_PRIORITY`), so on a CUDA + Intel host idle work lands on the card rather than rotating onto the iGPU.

### Priority Detection Flow (/detect-language)

```mermaid
graph TD
    START["Detection Request: /detect-language or /detectlang"] --> SAMPLING["Strategic Sampling: 1-15 Zones"]
    SAMPLING --> MONTAGE["Batch Montage: FFmpeg Concat (16kHz Stereo)"]
    
    subgraph BATCH ["Consolidated Batch Pipeline"]
    MONTAGE --> ISOLATE["UVR Isolation (Single Pass - Direct, No Re-Lock)"]
    ISOLATE --> VAD["Global VAD Scan (One Pass)"]
    VAD --> BATCH_INF["Batch Inference Session"]
    
    subgraph LOOP ["In-Memory Slicing"]
    BATCH_INF --> SLICE["NumPy 30s Slice"]
    SLICE --> SPEECH{"Has Speech?"}
    SPEECH -->|Yes| ID["Whisper Identification (No VAD)"]
    SPEECH -->|No| NEXT["Next Slice"]
    ID --> NEXT
    end
    
    NEXT -->|All Done| VOTE["Squared Weighting Vote"]
    VOTE --> RETURN
    end
```

When no sample gives a confident vote (all silent, say), detection falls back to the whole file (`language_detection_core.run_language_detection`). Every engine reads one 30-second window for language ID, so that fallback cuts its window from the first speech the VAD finds (`speech_window`, from the start of the first padded region) instead of reading the opening 30 seconds. A file that opens on silence, music or a logo is then identified from its first dialog. When the VAD finds no speech the fallback answers "no speech" (confidence 0) without asking the model, as before; with VAD skipped the window starts at 0 s. The montage votes, batch windows and gap-fill slices keep reading their own input from its start.

---

## 🔒 Granular Resource Orchestration

### 1. Nesting-Safe Hardware Locks

The system avoids re-locking during nested sub-stages structurally rather than through a reentrant lock: a high-level task (like a full transcription request) claims a hardware unit once via `model_lock_ctx()` (gated by a single global `threading.Semaphore(accel_limit)` that bounds total concurrent hardware claims; which *specific* unit is assigned comes from `STATE.hw_pool`, a separate FIFO queue of hardware-unit entries), and internal sub-stages call dedicated non-locking "_direct" entry points (e.g. `run_vocal_isolation_direct`, `run_batch_language_detection_direct`, `run_language_detection_core`) that skip acquisition entirely, so the already-claimed unit is shared across:

1. **Vocal Isolation (UVR)**
2. **Language Identification (Whisper)**
3. **ASR Transcription (Whisper)**
4. **Speaker Diarization (WhisperX)**

This prevents deadlocks where a task might release a unit between stages and be unable to reclaim it due to high queue volume, without requiring the lock itself to support reentry.

### 2. Deadlock-Free Priority Resumption

The system utilizes a **Cooperative Yielding** pattern combined with an automated `release_priority` cleanup. High-priority tasks (like `/detect-language`) can signal active transcriptions to pause. Priority tasks are not globally serialized and may run in parallel across multiple available/borrowed units, while same-priority FIFO ordering is preserved at acquisition boundaries. Once a priority task completes, the context manager automatically triggers unit-scoped resumption signaling, ensuring paused tasks continue exactly where they left off.

A paused decode resumes from the end of its last kept segment (`resumable_decode`). A call that already carries clips keeps resuming on clips. A whole-file call resumes on clips on engines that decode `clip_timestamps` (FASTER-WHISPER, PARAKEET, CANARY); on INTEL-WHISPER, OPENAI-WHISPER and WHISPERX (judged by the engine serving the unit, so `HYBRID_ENGINES` is respected) it resumes on a slice of the file from that point, decoded with the original call and language and shifted back onto the file's timeline (`resume_tail`). Whether a call carries clips in the first place is decided by `speech_clips._clipping_applies`, which still reads `ASR_ENGINE` (a known gap under `HYBRID_ENGINES`). See docs/CONCURRENCY.md.

- **Standard Task Yielding**: Standard tasks yield resource acquisition and loop-sleep instead of blocking on the model lock semaphore whenever priority tasks are present in the registry, preventing priority starvation.
- **Priority Preemption Bypass**: Running priority tasks ignore preemption requests, preventing them from pausing themselves if multiple priority tasks are queued.
- **Preemption Visibility**: Preempted tasks temporarily transition to `"queued"` status with a `"Paused for Priority Task"` stage, ensuring they display in the dashboard queue.
- **Unit-Scoped Gating Only**: Pause/resume gates that affect execution are limited to per-hardware-unit sync entries in `STATE.unit_sync[unit_id]`. Shared scheduler events are compatibility mirrors only and are not used as execution gates.
- **Arrival-Aware FIFO Acquisition**: The scheduler records a `task_arrival_order` timestamp for each task and uses `has_earlier_task()` to enforce FIFO only among tasks of the same priority tier at hardware-acquisition time.
- **Waiting-Only Blocking Rule**: Same-tier FIFO blocking applies only while earlier tasks are still waiting for hardware (`initializing`/`queued` without `unit_id`), avoiding starvation when earlier tasks are already actively executing on another accelerator.
- **Centralized Storage Hygiene**: Implements a request-scoped `tracked_files` registry. Every transient file (uploaded media, standardized WAVs, HQ prepared files, and isolated stems) is registered upon creation; AnyIO worker-thread context copies share that registry with the route. A mandatory `cleanup_files()` call in the request's `finally` block ensures a **100% deletion rate**, eliminating storage leaks even after fatal errors.

### 3. Model Lifecycle & Idle Timeout

The system supports two model lifecycle strategies, configured via environment variables:

| Strategy | Config | Behavior |
| :--- | :--- | :--- |
| **Aggressive Offload** | `AGGRESSIVE_OFFLOAD=false` | Models are unloaded from memory immediately when active sessions drop to zero. |
| **Idle Timeout** | `MODEL_IDLE_TIMEOUT=300` (default) | A deferred `threading.Timer` is started after the last task completes. Models are only purged after the configured idle period (in seconds) elapses with zero active sessions. New incoming tasks cancel the pending timer, keeping models warm for bursty workloads. |

When `MODEL_IDLE_TIMEOUT > 0` (or defaults to `300`), it takes precedence over `AGGRESSIVE_OFFLOAD`. The timer is started lazily on the first session decrement that brings the active count to zero. If a new task arrives while the cleanup routine is actively executing, the system allows the cleanup to complete and re-initializes models on demand.

```mermaid
graph TD
    DEC["Session Decrement"] --> CHK{"Active == 0?"}
    CHK -->|No| DONE["Continue"]
    CHK -->|Yes| TIMEOUT{"IDLE_TIMEOUT > 0?"}
    TIMEOUT -->|Yes| CANCEL["Cancel Existing Timer (if any)"]
    CANCEL --> START["Start Deferred Timer"]
    TIMEOUT -->|No| AGG{"AGGRESSIVE_OFFLOAD?"}
    AGG -->|Yes| UNLOAD["unload_models()"]
    AGG -->|No| DONE
    START --> WAIT["Wait (IDLE_TIMEOUT seconds)"]
    WAIT -->|Timer Fires| LOCKCHK{"Active still == 0?"}
    LOCKCHK -->|Yes| UNLOAD
    LOCKCHK -->|No| DONE
    WAIT -->|New Task Arrives| CANCEL2["Timer Cancelled"]
    CANCEL2 --> DONE
```

### 4. Real-time Observability Engine

The system features a thread-aware logging and telemetry engine designed for industrial reliability:

- **Hardened Diagnostic Logging**: Implements a persistent, idempotent logging architecture. The `whisper_pro.log` stream is guaranteed across application lifecycles via a hardened initialization sequence that survives global resets.
- **Thread-Isolated Buffers**: Utilizing a custom `TaskLogFilter`, logs are redirected to a thread-local buffer (`TASK_LOGS`) in real-time. This allows the dashboard to display execution logs specific to an active task without inter-thread noise.
- **Real-Time Synchronization**: The log download endpoint features a mandatory flush-to-disk sequence and zero-caching headers, ensuring diagnostics are always current.
- **Telemetry Downsampling**: A dual-layer downsampling strategy caps telemetry data at 300 points for dashboard chart rendering. Server-side downsampling in `telemetry.py` reduces payloads before transmission, while client-side downsampling in `dashboard_ui.py` provides an additional safety net for chart performance.
- **Hardware Utilization Probes**: `metrics_discovery.py` assembles per-unit utilization for CUDA, Intel GPU, and Intel NPU. CUDA uses `nvidia-smi` as the primary source and falls back to activity inference when direct telemetry is unavailable. Intel GPU and NPU probe in strict order: native Linux device counters, then Windows performance counters, and only then task/activity inference. The dashboard consumes the resulting `telemetry.hardware_util` map keyed by unit id, with legacy fields kept only for compatibility.
- **Engine Precision in `/status`**: `engines.whisper.compute_type` reports the precision of the weights the configured engine runs (`modules/core/model_precision.py`). For INTEL-WHISPER it is read from the element types of the decoder IR's constant (weight) layers, once per file version (a failed read is retried on the next poll): `int4` or `int8` when any integer weight type is present, else `fp16`/`bf16`/`fp32`. Before the IR exists it is taken from the model name, and the default cache directory answers with the provisioned export (`OpenVINO/whisper-large-v3-fp16-ov`, so `fp16`); only the directory's own name counts, and a custom directory with no hint reports `unverified`. Parakeet and Canary report their onnx-asr export (`int8` or `fp32`). The CTranslate2 engines report `COMPUTE_TYPE` as they run it, `int8` when a half-precision type falls back on CPU. openai-whisper reports `fp16`, or `fp32` on CPU. `compute_type` describes the primary engine; `precision_by_engine` lists every engine in use, which on a hybrid host includes the OpenVINO unit. Before this, every engine showed `COMPUTE_TYPE`, so an Intel GPU running the fp16 export reported `int8`.
- **Service Analytics**: The `/analytics` endpoint and dedicated analytics UI (`analytics_ui.py`) provide cumulative and daily breakdowns of task counts, durations, and usage patterns separated by HTTP endpoint surface (`/asr`, `/detect-language`/`/detectlang`, and `/v1/audio/...`) from persistent task history. The analytics dashboard composes modular HTML/CSS plus foldered JS under `modules/monitoring/templates/analytics/`, loaded in deterministic order from `templates/analytics_js_files.txt`.
- **Industrial Quality Standard**: The entire ecosystem is maintained with a strict **10.00/10 Pylint score**, strict **Ruff static analysis and formatting compliance** at `140` columns, strict **Flake8 compliance** (`max-line-length=140`, no ignore directives), and **>90% test coverage** across all modules and tests, representing a zero-regression baseline for enterprise deployments.
- **Incremental Dashboard Updates**: The monitoring UI utilizes an incremental DOM update pattern to maintain scroll positions in log buffers and live streams while polling the `/status` endpoint every 2 seconds. Dashboard JS is split across `modules/monitoring/templates/dashboard/core/`, `modules/monitoring/templates/dashboard/features/`, plus the orchestration entrypoint `modules/monitoring/templates/dashboard/main.js`, and concatenated in deterministic manifest order from `templates/dashboard_js_files.txt`.
- **O(1) Live Subtitle Updates**: Appends pre-formatted subtitle blocks incrementally to the live SRT display stream during processing instead of doing full $O(N^2)$ stream reconstructions, preventing performance bottlenecks and memory bloat on large media files.

### 5. Long-Movie Processing & Audio Chunking

- **Intel ASR Chunking & Streaming**: Refactored OpenVINO engine transcription (`IntelWhisperEngine`) to split long media files dynamically into structured chunks (configured via `INTEL_ASR_CHUNK_DURATION`, default 300 seconds), guided by speech VAD timestamps (`find_split_points()`), and auto-detecting/locking the language on the first chunk to ensure stability on very long movies. Standalone language detection on the Intel engine passes only the first 30-second window to inference: OpenVINO GenAI's `generate()` with `max_new_tokens=1` never returns on longer audio, so the engine cuts its input to one encoder window, matching the faster-whisper and openai-whisper engines. A path input is still decoded in full before the cut, so decode time and memory grow with the input; the whole-file fallback hands it a 30-second window file instead.
- **UVR Chunk Progress Tracking**: Patches the UVR vocal separation process dynamically on the scheduler to compute and emit real-time chunk progress status according to `UVR_CHUNK_DURATION` (default 600 seconds) to prevent visual hangs. Duration probing utilizes native container probe precedence in `modules.core.pcm_helpers` so video containers (`.mkv`, `.mp4`) and high-sample-rate stereo WAV files are accurately measured without inflation from raw-PCM input flags.
- **Graceful Temp-Storage Fallback**: Establishes a 2GB minimum free space threshold and 1.5x file-size headroom multiplier to fallback gracefully to persistent storage (`PERSISTENT_TEMP_DIR`) when tmpfs runs low on space.

### 6. Model Download Integrity & Self-Healing

All ingested models and neural weights are protected by `modules/core/model_integrity.py`:

- **Structural & Checksum Verification**: Validates artifact completeness before inference (CTranslate2 structure & binary size $\ge 10\text{ MB}$, OpenVINO XML/BIN pairs with binary size $\ge 50\text{ MB}$, and SHA-256 for UVR & Silero VAD ONNX models).
- **Auto-Purge & Redownload**: Damaged or truncated model files are automatically purged from disk cache with bounded retry mechanisms (`download_with_integrity_retry`) in preload scripts and inference engine initializers.

---

## 🏐 Hardware Interface & Host Dependencies

- **Intel NPU/GPU**: Leverages `/dev/dri` and `/dev/accel` nodes.
- **NVIDIA CUDA**: Requires the **NVIDIA Container Toolkit** on the host.
- **AMD GPU (ROCm)**: Leverages `/dev/kfd` and `/dev/dri` on Linux, and `/dev/dxg` (the WSL2 GPU bridge) when running under WSL2 -- the same ROCm stack either way, not a separate DirectML path. `onnxruntime-rocm` is isolated under `/app/libs/amd` and loaded automatically when AMD hardware is detected; published images ship ROCm kernels for consumer Radeon RDNA2/RDNA3/RDNA4. What runs where differs by target: on `amd`, UVR vocal isolation offloads to the AMD GPU through ONNX Runtime ROCm while Whisper ASR stays on the CPU, because CTranslate2 has no ROCm backend. The opt-in `amd-rocm-torch` target adds a ROCm PyTorch build, which puts OpenAI-Whisper on the GPU as well; Faster-Whisper remains on the CPU there too.
- **SSD Optimization**: All transient I/O is redirected to a RAM-backed `tmpfs` volume to prevent physical wear.
- **Standardization Layer**: All incoming media (MKV, AVI, MP4, etc.) is standardized to 16kHz Mono WAV before entering the pipeline, ensuring consistent results across all formats.
- **Diarization Models**: WhisperX alignment and PyAnnote diarization models are cached per hardware unit in `ALIGN_POOL` and `DIARIZE_POOL`. These are purged alongside Whisper models during `unload_models()`.

---

## 🛡️ Security & Access Control Architecture

The system incorporates a defense-in-depth security layer implemented in `modules/api/support/security.py`:

```mermaid
graph TD
    REQ["Incoming HTTP Request"] --> CORS["CORS Resolution & Origin Verification"]
    CORS -->|Invalid Origin (browser headers blocked)| AUTH{"Auth Configured?"}
    CORS -->|Valid / Local Origin| AUTH{"Auth Configured?"}
    
    AUTH -->|API_KEY / ADMIN_API_KEY| KEY_CHK{"Constant-Time Key Match"}
    KEY_CHK -->|Mismatch / Missing| REJ_AUTH["401 Unauthorized"]
    KEY_CHK -->|Authorized| ROUTE["Protected Handler"]
    
    AUTH -->|No Keys Set (Local Mode)| CSRF{"State Changing Endpoint?"}
    CSRF -->|Yes: /system/settings, /system/...|     ORIGIN_CHK{"Origin / Referer Present And Match Host?"}
    ORIGIN_CHK -->|Missing Headers Or Cross-Origin Mismatch| REJ_CSRF["403 Forbidden (CSRF)"]
    ORIGIN_CHK -->|Trusted / Same-Host| AUDIT["Audit Logger"]
    CSRF -->|No: Read-Only| ROUTE
    
    AUDIT --> VALIDATE{"Payload Validation"}
    VALIDATE -->|Disallowed Model| REJ_MODEL["400 Bad Request (Model Allowlist)"]
    VALIDATE -->|Invalid Device| REJ_DEV["400 Bad Request (Device Whitelist)"]
    VALIDATE -->|Valid| ROUTE
```

### 1. CORS Defense-in-Depth

- **No Wildcard Default**: Unlike standard FastAPI defaults, wildcard cross-origin access (`*`) is disabled unless `CORS_ALLOW_ALL=true` or `CORS_ORIGINS=*` is explicitly set.
- **Strict Allowlist**: Only explicit domains configured in `CORS_ORIGINS` are accepted.

### 2. Dual-Tier Authentication & Anti-CSRF

- **`API_KEY`**: Authenticates general API usage (`/asr`, `/detect-language`, `/status`, `/history`).
- **`ADMIN_API_KEY`**: Distinct, explicitly configured credential for administrative endpoints (`/system/settings`, `/system/history/clear`, `/system/telemetry/clear`, `/system/cleanup`, `/logs/download`). Does not fall back to `API_KEY`.
- **Anti-CSRF Origin Validation**: In unauthenticated/local setups, state-modifying administrative endpoints require Origin or Referer and verify the value against the request host or CORS allowlist. Missing both headers, or a cross-origin mismatch, returns `403` to prevent browser drive-by data destruction.

### 3. Model Supply Chain & Parameter Hardening

- **Strict Model Allowlist (`is_valid_model_name`)**: Restricts runtime model changes to standard Faster-Whisper/OpenAI models, official Hugging Face repositories (`Systran/faster-whisper-*`, `openai/whisper-*`), local `/app/system_models` or `/models` paths, and explicit entries in `ALLOWED_MODELS`. Rejects arbitrary repositories and path traversals (`..`).
- **Device & Range Whitelists**: Restricts hardware targets to `{"AUTO", "CUDA", "CPU", "NPU", "GPU", "AMD"}` and bounds retention configurations within safe limits (1-720 hours for telemetry, 1-90 days for logs).
- **Security Audit Logging**: Logs administrative modifications (`audit_log_admin_action`) recording caller IP, User-Agent, and modified parameters.

---

## 🛠 Project Structure

```text
/
├── whisper_pro_asr.py        # Master entry point
├── modules/                 # Service Logic
│   ├── core/                # Core runtime modules
│   │   ├── bootstrap.py     # Hardware path patching & library redirection
│   │   ├── config.py        # Global settings (DIARIZATION_HF_TOKEN, MODEL_IDLE_TIMEOUT, etc.)
│   │   ├── config_helpers.py # Hardware detection helpers (AMD, Intel, CUDA state)
│   │   ├── constants.py     # Shared constants
│   │   ├── engine_registry.py # AUTO default engine + device ordering, NeMo engine tables
│   │   ├── nemo_catalog.py  # Pinned NeMo ONNX models (Parakeet/Canary) and their files
│   │   ├── config_nemo.py   # NEMO_* settings
│   │   ├── config_intel.py  # INTEL_WORD_TIMESTAMPS, INTEL_WORD_LEAD_SEC, INTEL_KEEP_DRIFTED_GRID_WORDS, INTEL_WORKER_GPU_MEM_LIMIT_MB, INTEL_WORKER_GPU_MEM_HEADROOM_MB, INTEL_WORKER_RECYCLE_REQUESTS, INTEL_REPETITION_PENALTY, INTEL_MAX_NEW_TOKENS_EN, INTEL_MAX_NEW_TOKENS, INTEL_GPU_BEAM_SEARCH, INTEL_BEAM_NO_REPEAT_NGRAM_SIZE, INTEL_VAD_MODE, INTEL_VAD_MODE, INTEL_VAD_THRESHOLD
│   │   ├── config_intel_timing.py # INTEL_SEGMENT_TIMING
│   │   ├── logging_setup.py # Task-specific logging
│   │   ├── process_exec.py  # Subprocess execution helpers
│   │   ├── subtitles.py     # Subtitle formatting (SRT/VTT wrapping, promo card)
│   │   ├── subtitle_layout.py  # Default SRT/VTT cue layout (no max_line_width)
│   │   ├── config_subtitles.py # SUBTITLE_DEFAULT_LAYOUT and its limits
│   │   ├── config_sung.py      # SUNG_LINES, its thresholds and tagger step; SUNG_LINES_MARKS
│   │   ├── config_loop_guards.py # HALLUCINATION_COMPRESSION_RATIO
│   │   ├── config_uvr.py    # UVR_MDX_BATCH_SIZE, UVR_MDX_OVERLAP, UVR_OPENVINO_PRECISION/OPTIONS
│   │   ├── utils.py         # System & audio utilities
│   │   └── utils_helpers.py # Low-level utility helpers
│   ├── api/                 # API Layer
│   │   ├── routes/          # Endpoint modules
│   │   │   ├── asr.py       # /asr, /v1/audio/transcriptions, /v1/audio/translations
│   │   │   ├── detect.py    # /detect-language
│   │   │   └── system.py    # /dashboard, /status, /system/settings, /analytics, /history
│   │   └── support/         # Shared route helpers
│   │       ├── request_utils.py
│   │       ├── security.py  # CORS, API key auth, admin endpoint protection
│   │       ├── upload_extraction.py
│   │       └── local_path.py
│   ├── inference/           # ML Engine
│   │   ├── runtime/         # Orchestration and lifecycle
│   │   │   ├── model_manager.py
│   │   │   ├── model_segment_processing.py
│   │   │   ├── word_timing.py   # word_timing field (dtw / asr / align / mixed) and the INTEL lead marker
│   │   │   ├── vad_threshold.py # the request's Silero threshold: INTEL_VAD_THRESHOLD on INTEL-WHISPER, VAD_THRESHOLD otherwise
│   │   │   └── concurrency.py
│   │   ├── scheduler/       # Scheduling state and policies
│   │   │   ├── __init__.py
│   │   │   ├── state_helpers.py
│   │   │   ├── task_helpers.py
│   │   │   └── ordering.py
│   │   ├── pipeline/        # Audio and transcript pipeline stages
│   │   │   ├── preprocessing/ # UVR vocal separation subpackage
│   │   │   │   ├── __init__.py
│   │   │   │   ├── execution.py
│   │   │   │   ├── helpers.py
│   │   │   │   └── provider.py
│   │   │   ├── openvino_provider_dispatch.py
│   │   │   ├── mdx_batching.py  # UVR_MDX_BATCH_SIZE > 1: several MDX windows per model call
│   │   │   ├── vad.py
│   │   │   ├── language_detection.py
│   │   │   ├── language_detection_core.py
│   │   │   ├── diarization.py
│   │   │   ├── speech_check.py
│   │   │   ├── sung_lines.py    # SUNG_LINES: flags sung segments, drops background songs on isolated requests
│   │   │   ├── sung_rule.py     # The rule: sung by tagger ratio, runs matched to the file's dialogue speakers
│   │   │   ├── sound_tagger.py  # Speech/Singing per second (PANNs MobileNetV2, numpy)
│   │   │   ├── voice_embedder.py # Speaker embedding per segment from the vocal stem (WeSpeaker ResNet34, ONNX)
│   │   │   ├── sung_models.py   # The two models: fetched (sha256-pinned) on first use, kept loaded
│   │   │   └── post_processing.py
│   │   └── engines/         # Backend-specific ASR engines
│   │       ├── base.py
│   │       ├── engine_factory.py
│   │       ├── faster_whisper_engine.py
│   │       ├── openai_whisper_engine.py
│   │       ├── intel_engine.py
│   │       ├── intel_compact.py     # INTEL_VAD_MODE=compact: decode the joined speech regions, map times back
│   │       ├── intel_words.py       # OpenVINO word timings -> words per segment (INTEL_WORD_TIMESTAMPS)
│   │       ├── intel_tokens.py      # Per-window max_new_tokens by language (INTEL_MAX_NEW_TOKENS_EN, INTEL_MAX_NEW_TOKENS)
│   │       ├── intel_drift.py       # Drifted whole-second grid runs: found, logged, kept (INTEL_KEEP_DRIFTED_GRID_WORDS)
│   │       ├── gpu_memory.py        # This process's GPU memory from DRM fdinfo (the worker's per-request reading)
│   │       ├── worker_recycle.py    # When to recycle the isolated INTEL worker (limit from INTEL_WORKER_GPU_MEM_LIMIT_MB or the card minus INTEL_WORKER_GPU_MEM_HEADROOM_MB; INTEL_WORKER_RECYCLE_REQUESTS); counts recycles per hour
│   │       ├── intel_timing.py      # INTEL speech mask + segment times corrected after decoding
│   │       ├── whisperx_engine.py
│   │       ├── whisperx_worker.py         # Isolated child-process entrypoint (spawn)
│   │       ├── whisperx_worker_client.py  # Parent-side client that owns the worker
│   │       ├── nemo_onnx_engine.py  # PARAKEET/CANARY: NeMo model + Whisper companion
│   │       ├── nemo_routing.py      # Which model serves a call
│   │       ├── nemo_chunking.py     # Clips / VAD / quiet-point splitting to <=20 s
│   │       ├── nemo_segments.py     # Token times -> words -> subtitle lines
│   │       └── nemo_runtime.py      # ONNX Runtime provider choice, warm-up, CPU fallback
│   └── monitoring/          # Dashboard, Telemetry & Metrics
│       ├── dashboard.py     # Dashboard entry point
│       ├── error_reporting.py # Sentry crashes + analytics event catalog (off by default in this build: only with your own SENTRY_DSN; opt out via SENTRY_ENABLED=false or dashboard)
│       ├── task_analytics.py  # task.completed / task.preempted properties and startup hardware tags for Sentry
│       ├── dashboard_ui.py  # Material Design dashboard renderer (loads from templates)
│       ├── analytics_ui.py  # Dynamic loader for analytics UI (loads from templates)
│       ├── templates/       # HTML, CSS, and JS dashboard/analytics templates
│       │   ├── dashboard.html
│       │   ├── dashboard.css
│       │   ├── responsive_shared.css   # breakpoints, loaded first
│       │   ├── m3_expressive.css       # Material 3 Expressive tokens + components, loaded last
│       │   ├── dashboard_js_files.txt
│       │   ├── dashboard/
│       │   │   ├── core/
│       │   │   │   ├── state.js
│       │   │   │   └── utils.js
│       │   │   ├── main.js
│       │   │   └── features/
│       │   │       ├── charts.js
│       │   │       ├── audit.js
│       │   │       ├── task_filter_history.js
│       │   │       ├── speed_status.js
│       │   │       ├── runtime.js
│       │   │       └── active_tasks.js
│       │   ├── analytics.html
│       │   ├── analytics.css
│       │   ├── analytics_js_files.txt
│       │   └── analytics/
│       │       └── main.js
│       ├── telemetry.py     # Real-time telemetry collection
│       ├── telemetry_manager.py  # Persistent telemetry history
│       ├── history_manager.py    # Task history (dual-tier storage)
│       ├── metrics_discovery.py  # Hardware metrics detection
│       └── metrics_amd.py   # AMD GPU utilization tracking
├── tests/                   # Performance & Unit Test Suites
│   ├── e2e/                 # Playwright Frontend E2E UI Specs (Lifecycle, Filters, Concurrency)
│   ├── inference/           # Diarization, Language Detection, Scheduler tests
│   ├── integration/         # API routes, Concurrency (matrix, traffic volume, yielding, idle timeout)
│   │   └── concurrency/     # End-to-end hardware matrix, preemption stages, and idle reclamation
│   ├── monitoring/          # Dashboard, History, Telemetry tests
│   ├── performance/         # Coverage, RAM, SSD optimization tests
│   └── unit/                # Config, Logging, Utils tests
├── Dockerfile               # Packaging Definition
└── docker-compose.yml       # Orchestration Template
```
