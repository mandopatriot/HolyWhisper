# Concurrency & Resource Orchestration

This document provides a technical reference for the multithreading and resource management strategies implemented in **Whisper Pro ASR**.

## Concurrency-First Contract

Concurrency correctness is Priority 1 for this project.

- The scheduler must avoid deadlock and livelock under normal operating assumptions.
- Synchronization waits in critical priority paths remain indefinite under saturation and should not fail due to simple scheduler timeouts.
- Lock ordering must remain consistent and documented.
- Concurrency behavior changes require matching liveness tests and docs updates before merge.

### Global Lock Order

To avoid cyclic waits, use this order whenever more than one primitive is involved:

1. `STATE.task_order_lock`
2. `STATE.task_registry_lock`
3. `STATE.priority_lock`
4. `STATE.model_lock`
5. preprocessor and model-internal locks

If a call path cannot preserve this order, it must use immutable snapshots to avoid nested lock acquisition.

---

## 🏗 Heterogeneous Model Pooling

Whisper Pro uses a **Hardware Resource Pool** to balance I/O-bound tasks, CPU-bound tasks, and multi-silicon AI inference.

### 1. The Locking Hierarchy

| Lock Name | Type | Scope | Responsibility |
| :--- | :--- | :--- | :--- |
| `STATE.model_lock` | `threading.Semaphore` | Global | Governs total parallel tasks based on physical hardware units. |
| `STATE.hw_pool` | `queue.Queue` | Global | Holds specific hardware IDs (e.g. `GPU.0`, `NPU.0`) for task assignment. |
| `model_lock_ctx` | Semaphore-backed claim + non-locking "_direct" sub-stage entry points | Per-Task | Allows nested sub-tasks (UVR → language detection → ASR) to share the same hardware claim without re-acquiring the lock. |
| `STATE.priority_lock` | `threading.Lock` | Global | Protects priority counters and pre-emption signals. |
| `_POOL_LOCK` | `threading.Lock` | Global | Serializes model loading and unloading operations to prevent race conditions during engine state transitions. `init_unit` takes it while holding a `STATE.model_lock` slot, so never wait for a slot while holding it. |
| `_OPENVINO_INIT_LOCKS[family]` | `threading.Lock` | Accelerator-family or CPU slot | Serializes first-time OpenVINO UVR initialization per accelerator family (`GPU`, `NPU`) while allowing GPU and NPU first-load paths to proceed independently; CPU slots retain independent locks. The isolated-worker test suite also verifies terminal result, formatted error, cancellation, and heartbeat stream contracts deterministically. |

### Threads for Waiting Requests

A transcription or language detection holds a thread from the moment it's accepted, also while it waits for a unit. Up to 40 transcriptions and 40 detections can hold one (`modules/api/support/job_threads.py`). Both limits are separate from the threads that answer the dashboard, `/status` and other quick requests, so a long queue doesn't block those. Later requests wait for a thread and aren't on the dashboard until they get one.

### Which Idle Unit a Task Takes

`STATE.hw_pool` is a FIFO, but `unit_choice.take_idle_unit` does not take its head blindly.
Under the queue's own mutex, and with the same bookkeeping `Queue.get` performs, it takes:

1. an idle unit the serving engine can drive (`engine_registry.engine_supports_unit`) in
   preference to one it cannot, and
2. among drivable idle units, the fastest kind by `AUTO_DEVICE_PRIORITY`
   (CUDA > GPU > NPU > CPU), keeping FIFO order between units of the same kind.

Only the choice among *idle* units changes; nothing waits longer, no lock is added, and a
non-drivable or slower unit is still taken when it is the only one free -- the pool keeps
every unit busy under load. Step 2 exists because PARAKEET drives both a CUDA card and
an Intel iGPU (123x vs 9x real time measured side by side); for INTEL-WHISPER on a GPU+NPU
host it prefers an idle GPU to an idle NPU. Regression tests: `tests/inference/scheduler/test_unit_choice.py`.

NeMo engines run in one isolated worker per ONNX Runtime family (`PARAKEET-CUDA`,
`PARAKEET-INTEL`, ...) instead of one per engine type; each worker channel keeps the same
single lock and finite call deadline as every other engine worker.

### Indefinite Wait Policy

- Unit pause confirmation waits remain active until the expected unit generation token is confirmed.
- Unit resume waits remain active until the targeted hardware unit is resumed.
- Hardware acquisition loops remain queued until a unit becomes available.
- Liveness is protected by cooperative yielding and regression tests, not timeout exceptions.

### What Wakes a Waiting Job

A job in line sleeps on `STATE.cond` and wakes nobody while it waits. The change that may let a job go wakes all of them, under the same lock, and each looks for itself whether it's its turn:

| Wakes the line | Where |
| :--- | :--- |
| A unit is free again, or can be borrowed | `concurrency._cleanup_unit_after_task`, `concurrency._set_pause_confirmed` |
| A job starts, fails, is cancelled or completes | `task_helpers.update_task_metadata`, on every new status except `queued` |
| A job is gone, or a language detection no longer holds the transcriptions back | `scheduler._finalize_registered_task`, `scheduler.release_priority` |

A job that joins the line wakes nobody. Code that lets a waiting job go in a new way has to wake the line too.

Some things wake nobody: a client that left, a stop, and a busy preprocessor on a unit that could be borrowed. For those the first job in line looks again every 0.5 s and the ones behind it every 5 s. While the models download, each job looks every 2 s. `tests/inference/scheduler/test_queue_wakeups.py` runs the line without these timers.

### Resource Orchestration Flow

```mermaid
graph TD
    REQ["Incoming Request"] --> CLS{"Endpoint Class?"}
    CLS -->|"/asr or /v1/audio/..."| STD["Standardization: 16kHz WAV"]
    CLS -->|"/detect-language or /detectlang"| TYPE{"Task Type?"}
    STD --> TYPE
    
    subgraph POOL ["Heterogeneous Unit Pool"]
    SLOT1["NVIDIA GPU (CUDA)"]
    SLOT2["Intel NPU (OpenVINO)"]
    SLOT3["Intel iGPU (OpenVINO)"]
    end
 
    subgraph TRANS_FLOW ["Unit-Pinned Processing"]
    TYPE -->|ASR| ALOCK["model_lock_ctx (Claim, then Direct Sub-stages)"]
    ALOCK --> CLAIM1["Claim Unit from Pool"]
    CLAIM1 --> AEXEC["Inference (Sub-tasks share Unit)"]
    AEXEC --> REL1["Return Unit to Pool"]
    end
 
    subgraph PRIO_FLOW ["Hardware-Aware Priority"]
    TYPE -->|Detection| PLOCK["_PRIORITY_LOCK"]
    PLOCK --> DLOCK["model_lock_ctx (Claim, then Direct Sub-stages)"]
    DLOCK --> CLAIM2["Claim Free Unit"]
    CLAIM2 --> MONTAGE["Batch Montage (FFmpeg 16kHz Stereo)"]
    MONTAGE --> DEXEC["Global VAD & In-Memory Batch ID"]
    DEXEC --> REL2["Return Unit to Pool"]
    end
```

---

## 🚦 Request Prioritization & Pre-emption

Whisper Pro implements a **Zero-Wait Detection** system that allows high-priority tasks to interrupt batch transcriptions only when the hardware is fully saturated.

### The Yielding Workflow

1. **Priority Arrival**: A high-priority `/detect-language` (or `/detectlang`) request enters the system.
2. **Hardware Check**: If any unit in the `_HW_POOL` is idle, it is claimed via `model_lock_ctx` and the task proceeds.
3. **Saturation Signal**: If all units are busy, the scheduler marks a targeted hardware unit as paused in `STATE.unit_sync[unit_id]`.
4. **Cooperative Yield**: The active transcription thread owning that unit checks the unit pause event at yield boundaries, releases its claimed hardware unit, confirms pause for the matching generation token, and waits on that same unit's resume event.
5. **Priority Execution**: The priority task claims the now-free unit and executes its batch montage pipeline.
6. **Automated Resumption**: Once the priority task completes, the `release_priority()` function is called (integrated into the `early_task_registration` cleanup). This clears the targeted unit pause request and sets that unit's resume event. The transcription thread re-acquires its unit and continues exactly where it left off. Only a vocal isolation in a worker process starts over, once at most.

> [!NOTE]
> **Current Priority Yielding Behavior**:
>
> - **Parallel Priority Capacity**: Priority tasks are not globally serialized; concurrent detect-language requests can run in parallel across multiple available/borrowed units.
> - **Standard Task Yielding**: Standard tasks yield resource acquisition and loop-sleep instead of blocking on the model lock semaphore whenever priority tasks are present in the registry, preventing priority starvation.
> - **Priority Preemption Bypass**: Running priority tasks ignore preemption requests, preventing them from pausing themselves if multiple priority tasks are queued.
> - **One Film per Question**: A question picks the film it interrupts once, the first busy unit in order. A film whose vocal isolation already started over once doesn't give way again, so the question prefers any other film. If there is none, it waits for that isolation to end or for another unit to get free. It doesn't pick again when a film on another unit starts later.
> - **Preemption Visibility**: Preempted tasks temporarily transition to `"queued"` status with a `"Paused for Priority Task"` stage, ensuring they display in the dashboard queue.
> - **Unit-Only Gating Rule**: All pause/resume synchronization that affects execution is bound to `STATE.unit_sync[unit_id]`; shared events are compatibility mirrors only and must not gate execution.
>
> **FIFO Within Priority Tier (Current Scheduler Semantics)**:
>
> - **Arrival Tracking**: The scheduler records per-task arrival timestamps (`task_arrival_order`) at early registration.
> - **Same-Tier FIFO**: Resource acquisition blocks only when an earlier task of the same priority tier is still waiting for hardware.
> - **Short Requests First**: Transcriptions of up to `SHORT_REQUEST_MAX_SEC` (130 s by default) go ahead of waiting films, three in a row at most. `SHORT_REQUESTS_FIRST=off` keeps the order they came in. It works for the first 40 transcriptions, the running ones included.
> - **A Unit That Can't Load**: With more than one unit, one whose engine doesn't load rests for 5 minutes, and its jobs go to the others. The log says so. `/status` still shows it as `ready`.
> - **No False Blocking**: Earlier tasks already running on a unit do not block later same-tier tasks from taking other available units.
> - **Priority Preserved**: Detect-language (priority) tasks are never blocked by earlier standard ASR tasks.
> - **Alias Equivalence**: `/detect-language` and `/detectlang` are treated identically by scheduler priority logic.
>
> **FFmpeg Coordination Note**:
>
> - `wait_for_priority()` does not block on shared FFmpeg drain counters.
> - **Scope**: Preemption decisions are based on hardware saturation, unit ownership, and unit-scoped pause/resume generation tokens.
>
> **Current ASR Route Checkpoints**:
>
> - **Pre-Vocal-Separation Yield**: `/asr` performs a cooperative `_check_preemption()` immediately after language detection.
> - **Pre-Inference Yield**: `/asr` performs a second cooperative `_check_preemption()` immediately before `run_transcription(...)` starts inference work.
> - **HQ-Prep FFmpeg Yield**: During `prepare_for_uvr(...)`, FFmpeg progress updates trigger cooperative yield callbacks at stage increments so priority tasks do not wait for full HQ preparation to finish.
> - **Goal**: Priority detect-language tasks can preempt both before expensive preprocessing and right before inference execution begins.
>
> **Stage-Transition Yielding (ASR Runtime)**:
>
> - The ASR flow performs cooperative `_check_preemption()` checks at stage boundaries (`Initializing`, `Language Detection`, `Vocal Separation`, `Inference`, and final completion update).
> - This ensures priority work can preempt on stage changes, not only during long-running inner loops.
>
> **A paused task holds no worker channel (v1.4.0)**:
>
> - An isolated engine serves one request at a time over a channel whose lock is held for
>   the life of a stream. A task that paused *inside* a stream -- between two decoded
>   segments, or between two per-region language detections -- therefore kept the channel
>   while the priority task that had asked for the pause waited for that same channel. On a
>   host with one unit and one worker that is a deadlock, and it was measured on the Intel
>   NUC (2026-09-12): one `/detect-language` from a subtitle client during a long-form
>   transcription left 41 requests queued, the health check unanswered and the CPU idle.
> - The blocking check now runs only when no stream is open. Per-region detection sends the
>   regions to the worker in chunks (`segment_languages.DETECTION_CHUNK`), each consumed to
>   the end, with the check between chunks. A decode asks a non-blocking
>   `resumable_decode.preemption_pending()` before each segment; when a pause is pending it
>   closes the stream (the channel cancels the worker-side decode and keeps the model),
>   waits in the ordinary flow, and then issues a new call for what is left -- the clips
>   past the last consumed segment, or the VAD's speech after that point for a whole-file
>   call. Gap-fill slices are consumed whole; their check runs between gaps.
> - INTEL-WHISPER hands over all the lines of a chunk at once, so there the pause takes the
>   lines that are ready first, for one second at most (`READY_LINES_SEC`). The worker is told
>   to stop before its next chunk (`worker_runtime.before_next_piece`), so no line it has
>   decoded is decoded again. Only with word timestamps, a last line that lasts whole
>   seconds can be held back until the next one is known, and is then decoded again. When the
>   question comes in the last chunk, nothing is left to decode, and the wait runs once the
>   stream has ended. A stop or a lost client doesn't take the ready lines.
> - FASTER-WHISPER doesn't hear a pause while it decodes a piece of a long lowercase run again
>   ([TUNING.md](TUNING.md#lowercase-streams-on-faster-whisper-fw_flat_redecode)). That took up to
>   11 s in twelve films. On a processor that needs over 30 s for it, the worker is ended and the
>   model loads again. No line is lost.
> - Clips are handed only to engines that decode them (`engine_registry.CLIP_TIMESTAMP_ENGINES`:
>   FASTER-WHISPER, PARAKEET). A whole-file decode -- a call that started without
>   clips -- on any other engine resumes on a slice of the file instead (`resume_tail`); a
>   call that started with clips keeps the clip resume. Only clip engines should get such a
>   call, but the check that decides it (`speech_clips._clipping_applies`) still reads
>   `ASR_ENGINE`, so on a `HYBRID_ENGINES` host the Intel units can be handed clips there; that
>   gap is outside the resume and not closed by it. The engine is the one serving the unit, read
>   from the model's `engine_type`, not `ASR_ENGINE`: with `HYBRID_ENGINES` an Intel unit runs
>   INTEL-WHISPER whatever `ASR_ENGINE` says. The slice is the audio from the end of the last kept segment
>   to the end of the file, decoded with the original call -- the request's own `vad_filter`,
>   and the language the first call already settled on -- with every segment and word time
>   moved back onto the file's timeline before it is consumed. The slice is removed once its
>   stream is consumed or abandoned, before any wait. Before this, the resume sent INTEL-WHISPER
>   clips with `vad_filter=False`. It ignored the clips and decoded the whole file again from
>   0 s without VAD (on an Arc A380, 2026-12-03, a pause at 604.5 s of a 37-minute episode
>   returned 571 segments for 438, the first ten minutes twice).
> - The isolated *preprocessing* worker has the same shape and got the same treatment: a
>   pause requested during a UVR pass (the transcription's own language-detection montage,
>   or a full-file isolation) used to block inside the separation stream with the
>   preprocessing channel held, while the priority task's own montage UVR waited for that
>   channel. The yield inside that stream now only asks; when a pause is pending it raises,
>   which the manager's contract turns into a cancelled worker-side separation and a freed
>   channel, the ordinary wait runs, and the separation is started again
>   (`resumable_decode.separate`). An in-process manager keeps its blocking yield.
> - A transcription gives up its isolation once at most, or it would never be done with a
>   detection every minute. From its second start on, only a lost client or a stop ends it.
>   The pause stays asked for: the detection takes a unit that gets free, or this one right
>   after the isolation, before the transcript (`test_film_isolation_starts_over_once.py`).
> - With `UVR_KEEP_PIECES=true` the finished pieces of an isolation are kept as hard links in the
>   job's folder, and the next start takes each one whose sound, model and settings are the same
>   (`preprocessing/finished_pieces.py`). From the second start on a job can then give its
>   isolation up again, but only after that start has kept a new piece, so it always gets
>   further. The one that is made again after a failure isn't new. Where nothing can be kept,
>   the rule above holds (`test_finished_pieces.py`).
> - Nothing already consumed is decoded twice, and the priority task's own detection runs
>   on a free channel. `tests/inference/runtime/test_resumable_decode.py` pins the invariant;
>   `test_resumable_decode_tail.py` and `test_resume_tail.py` pin the slice resume.

---

## 📦 High-Performance Batch Detection

While AI Inference is serialized per hardware unit, **Data Preparation** for language detection is optimized through a single-pass montage pipeline.

### 1. Consolidated Execution

In the `/detect-language` endpoint, the system uses a **Global VAD + In-Memory Slicing** strategy:

- **Montage Creation**: A single FFmpeg command extracts zone samples into one file.
- **Single-Pass Isolation**: UVR Separation is performed ONCE on the entire montage.
- **Global VAD Scan**: A single VAD pass identifies speech regions across all segments in memory.
- **In-Memory Slicing**: segments are sliced as NumPy arrays, avoiding any temporary file I/O for individual probes.
  
### 2. Efficiency Gains

By consolidating up to 15 probes into a single processing pass:

- **Latency**: Substantially reduced compared to sequential processing.
- **VAD Optimization**: Redundant VAD scans are eliminated. The inference engine processes raw audio segments only where the Global VAD has already confirmed speech presence.
- **Hardware Stability**: Prevents context-switching thrashing and ensures the accelerator (NPU/GPU) remains at peak utilization.

---

## 🛠 Resource Lifecycle & Keep-Alive

### 1. Session Tracking

- `_ACTIVE_SESSIONS`: Tasks currently in core execution.
- `_QUEUED_SESSIONS`: Tasks waiting for hardware availability.

### 2. Model Idle Timeout

The service supports a configurable **Model Idle Timeout** as an alternative to aggressive offloading:

| Variable | Default | Behavior |
| :--- | :--- | :--- |
| `AGGRESSIVE_OFFLOAD` | `false` | With `MODEL_IDLE_TIMEOUT=0`, unload all models as soon as active sessions reach zero. Whatever the timeout, unload the isolation model after every isolation. |
| `MODEL_IDLE_TIMEOUT` | `300` | A deferred `threading.Timer` is started after the last task completes. Models are only purged after the configured number of seconds with zero active sessions. New incoming tasks cancel and reschedule the timer. A timer that has already fired unloads nothing while a session is active. |

When `MODEL_IDLE_TIMEOUT > 0` (or defaults to `300`), it takes precedence over `AGGRESSIVE_OFFLOAD`. This allows models to remain warm in memory for rapid response to subsequent requests within the timeout window. If a new task arrives while the cleanup routine is actively executing (not just waiting for the timer), the system allows the cleanup to complete and re-initializes models on demand for the new task.

### 3. Storage & Memory Hygiene

The service implements a **Centralized Storage Hygiene** strategy. Every transient file created during a request (uploads, HQ prep files, isolated stems) is registered in a request-scoped `tracked_files` registry. The registry is shared with AnyIO worker-thread context copies, so a mandatory `cleanup_files()` call in the route's `finally` block reclaims assets created by asynchronous worker stages as well. Concurrency tests reset that context around each workload so parallel-test state cannot contaminate a hygiene assertion.

### 4. Dashboard Ordering Contract

- Active and history entries are sorted by task arrival/start time (`start_time`) to preserve operator-visible execution chronology.
- This ordering is deterministic and independent of map/dict iteration order.

### 5. CPU Constraint Enforcement

Vocal isolation on the CPU holds the `_CPU_LOCK`, so by default only one runs at a time in a process and several don't fight over the same cores. A film that is paused for a language detection gives its place back until it goes on, because the detection may need one. Decoding doesn't take the lock. A host without a card or an NPU has one CPU unit, so it runs one job at a time.

> [!IMPORTANT]
> **Hardware Enforcement**: `ASR_THREADS` and `ASR_PREPROCESS_THREADS` are maximums. The service caps both at `CPU_CORE_LIMIT` (4 by default, not read from the host).

---

## 🧪 End-to-End Concurrency & Lifecycle Test Suite

Whisper Pro ASR includes a comprehensive end-to-end concurrency test suite located in `tests/integration/concurrency/`:

| Module | Purpose & Coverage Scope |
| :--- | :--- |
| `concurrency_fixtures.py` | Shared hardware topology builders, realistic streaming pipeline mocks, and `ThreadPoolExecutor` request dispatchers. |
| `test_e2e_hw_matrix.py` | Hardware topologies (0 HW / CPU fallback, 1 HW, 2 HW dual, 3 HW triple, 4 HW quad) under concurrent traffic. |
| `test_e2e_traffic_volume.py` | Pure volume tiers (1, 5, 10 LD, ASR, v1 calls) and 25-request heavy mixed endpoint bursts. |
| `test_e2e_preemption_yielding_stages.py` | Pause & resume checkpoints across all pipeline stages (early init, FFmpeg, pre-UVR, mid-UVR multi-chunk, pre-inference, mid-inference generator, successive preemptions, cascading backlog hold). |
| `test_e2e_idle_timeout_reclamation.py` | Resource release after idle timeout (`MODEL_IDLE_TIMEOUT`), timer cancellation under traffic, full model pool purging, and thread-safe lazy reloading. |
| `test_e2e_advanced_edge_cases.py` | Idle unit stealing without preemption, priority task crash recovery, duplicate request coalescing, and 100% temporary file tracking hygiene. |
| `test_e2e_telemetry_ordering.py` | Real-time status polling, canonical enum validation, deterministic task ordering, live dashboard UI HTML template rendering (`/`), and absence of sentinel placeholder strings. |
| `tests/e2e/dashboard-concurrency-ui.spec.cjs` | Playwright E2E UI concurrency spec: quad hardware cluster badges, active sessions counter, preemption hint banners (`Paused for priority detect-language tasks`), and DOM zero-placeholder validation. |

### Validation Commands

```bash
# Run end-to-end concurrency suite in Docker
docker run --rm -v "$(pwd):/app" -w /app whisper-pro-asr-test python3 -m pytest tests/integration/concurrency/ -v

# Run Playwright E2E UI tests in Docker
docker run --rm -v "$(pwd):/app" -w /app whisper-pro-asr-test npm run test:e2e

# Verify Radon Rank-A cyclomatic complexity (complexity <= 5)
docker run --rm -v "$(pwd):/app" -w /app whisper-pro-asr-test bash -c 'VIOLATIONS=$(find tests/integration/concurrency -type f -name "*.py" -print0 | xargs -0 -r python3 -m radon cc -n B); if [ -n "$VIOLATIONS" ]; then echo "$VIOLATIONS"; exit 1; fi'

# Run full CI quality pipeline
scripts/ci/build-and-test.sh
```
