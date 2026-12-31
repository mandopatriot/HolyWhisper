# Performance Tuning

> [!NOTE]
> The accuracy numbers on this page come from each setting's own test runs. They're scored against the whole human subtitle, songs included, and "lines in silence" includes real lines shown at the wrong time. [COMPARISON.md](COMPARISON.md) scores dialogue on its own, so its numbers differ.

## Concurrency Safety First

Before throughput tuning, keep liveness and lock safety stable:

- Do not increase parallelism at the expense of queue fairness and scheduler liveness.
- Keep priority preemption behavior deterministic while allowing parallel execution across available hardware units.
- Validate tuning changes with concurrency stress tests, not only single-request benchmarks.

### Liveness-Related Runtime Guards

The scheduler uses queued waiting and cooperative yielding under contention. Tune throughput carefully and always validate with matching stress-test coverage so queued work eventually progresses.

## Default "Golden Standard"

| Setting | Value | Reason |
| --------- | ------- | -------- |
| Quantization | INT8 on the CPU, FP16 on a GPU | What `ASR_COMPUTE_TYPE=AUTO` and `INTEL-WHISPER`'s default weights give |
| Beam Size | 5, or 1 on an Intel GPU ([why](#intel-beam-search-intel_gpu_beam_search)) | Highest accuracy. `INTEL_GPU_BEAM_SEARCH` turns it on for an Intel GPU |

## Profiles

| Goal | Beam | Notes |
| ------ | ------ | ------- |
| **Quality** | 5 | Default |
| **Speed** | 1 | Fastest, lower accuracy |
| **Low RAM** | 1 | For <16GB systems |

> [!NOTE]
> UVR preprocessing uses a dedicated OpenVINO configuration for stability under mixed GPU/NPU detect-language bursts:
>
> - OpenVINO UVR sessions are pinned to `num_streams=1`.
> - OpenVINO UVR sessions get no OpenVINO cache on disk, because loading a compiled model back from it has crashed the process on an Intel GPU.

## Long Movies (4h+)

- **Intel ASR Chunking & Streaming**: For Intel Whisper runtime workloads, set `INTEL_ASR_CHUNK_DURATION` (default `300` seconds) to chunk audio processing. This keeps long jobs bounded and preserves continuous progress metrics. `INTEL-WHISPER` accelerates ASR on Intel GPUs; Intel NPUs are for vocal isolation, so ASR falls back to CPU when no Intel GPU is available.
- **Intel segment timing**: see [Intel segment timing](#intel-segment-timing) below.
- **UVR Preprocessing Chunking**: Set `UVR_CHUNK_DURATION` (default `600` seconds / 10 minutes) to segment vocal separation. This caps peak RAM utilization and enables periodic chunk-level progress updates on the dashboard.
- **Bazarr's transcription/translation timeout**: Set to `54000` (15 hours) for high reliability.
- **RAM**: 32GB recommended for language detection on extremely large libraries.
- **`FASTER-WHISPER` on a processor with little memory**: two hours of film with two language questions went through with a limit of 6 GB. The most the server took was 4.6 GB. With 2.3.0 a film of 90 minutes failed there with a `500` after the first question. This was measured with large-v3-turbo and without vocal isolation of the film. With it on, more is needed.

## Troubleshooting

| Issue | Fix |
| ------- | ----- |
| NPU preprocessing fails or hangs | Leave the NPU out with `MAX_NPU_UNITS=0`, or reduce `UVR_CHUNK_DURATION` so each separation pass fits the NPU's static-shape memory budget. `ASR_BEAM_SIZE` is a decoder setting and does not affect UVR. The NPU is not an ASR execution target. |
| Model load fails | The log says why. If memory is short, free some or set a smaller `ASR_MODEL` |
| Build fails | Check disk space/RAM (~17GB needed) |
| Slow first run | Normal — OpenVINO compilation for Intel GPU/NPU preprocessing can take 2–5 min |

## 🛠 Hardware Acceleration (FFmpeg)

`FFMPEG_HWACCEL` has no effect on speed. The service decodes only the audio, and FFmpeg's hardware decoding is for video. Leave it at `none`.

## 🧩 Granular Resource Orchestration

As of v1.0.4, you can control exactly how many hardware units the service utilizes:

- **`MAX_CUDA_UNITS`**: Caps NVIDIA GPUs utilized.
- **`MAX_GPU_UNITS` / `MAX_NPU_UNITS`**: Caps Intel Silicon units.
- **`MAX_CPU_UNITS`**: Leave it at 1. A higher number doesn't run more jobs at once on the CPU, it divides `CPU_CORE_LIMIT` (default 4) and leaves each job fewer threads.

## 🧠 Model Lifecycle Management

The service provides two strategies for managing model memory when the system is idle:

### Unload at once

```yaml
environment:
  - AGGRESSIVE_OFFLOAD=true
  - MODEL_IDLE_TIMEOUT=0

```

Off by default. Both lines are needed, because an idle timeout above 0 wins. Models are immediately unloaded from memory when all active sessions complete and no tasks remain waiting in the queue. This is ideal for shared-resource environments where RAM must be reclaimed as fast as possible without interrupting work that is already queued.
Reclaim logs report process RSS explicitly (`RAM(RSS)`) and, on NVIDIA hosts with `nvidia-smi` available, include CUDA VRAM before/after plus delta.

### Idle Timeout (Default)

```yaml
environment:
  - MODEL_IDLE_TIMEOUT=300

```

When set to a positive value (in seconds), models remain warm in memory after the last session completes. A deferred `threading.Timer` is started after the last task finishes and only purges models after the timeout elapses. If new tasks arrive during the waiting period, the timer is automatically cancelled and rescheduled, keeping models warm for bursty workloads.

> [!TIP]
> The default, 300 (5 minutes), is a good balance between memory efficiency and response latency. The deferred timer has zero CPU overhead while waiting (compared to the previous polling approach).

When `MODEL_IDLE_TIMEOUT > 0`, it takes precedence over `AGGRESSIVE_OFFLOAD`.

## ⚙️ ASR Backend Engines (ASR_ENGINE)

The service supports multiple ASR backend engines to run inference. You can configure this using the `ASR_ENGINE` environment variable. The following options are available:

- **`AUTO`** (Default): The configured default value of `ASR_ENGINE`. Always resolves to `FASTER-WHISPER`, for reproducible decoding across hardware.
  Hardware selection still chooses the task's unit; CUDA accelerates Faster-Whisper, while
  Intel units remain available for preprocessing. `ASR_DEVICE=GPU` or `NPU` leaves only
  that kind of unit in use, and an explicit engine selects an engine-specific backend.
- **`FASTER-WHISPER`**: Uses the CTranslate2 engine, and is what `AUTO` resolves to. This is the recommended choice for general CPU and NVIDIA CUDA environments, offering extremely fast processing and low memory footprint.
- **`INTEL-WHISPER`**: Uses the Intel Whisper engine (`IntelWhisperEngine`) on Intel Integrated/Arc GPUs. Intel NPUs accelerate vocal isolation only. With no Intel GPU or NPU in the host, and on a CPU unit of any host, `ASR_ENGINE=INTEL-WHISPER` decodes with `FASTER-WHISPER` instead (logged at startup); OpenVINO on the CPU cannot be selected, and happens only as the fallback of an NPU unit that cannot execute the model.
- **`PARAKEET`**: NVIDIA NeMo models on onnx-asr, with a Whisper companion for language detection and the languages they do not cover (see [REFERENCE.md](REFERENCE.md)). Tuning knobs:
  - `NEMO_BATCH_SIZE` (default 4): throughput against device memory. Parakeet on an RTX 3080 laptop ran 82x real time at 1 and 123x at 4. It is also the longest a preemption waits, since the stream is checked between batches.
  - `NEMO_MAX_CHUNK_SEC` (default 20): the longest item per call; the exports are not trained past ~30 s.
  - `NEMO_QUANTIZATION`: leave on `AUTO`. int8 halves memory on the CPU at equal speed (4.0x vs 4.3x real time on an i9-11900H, 4 threads) but is 15x slower on CUDA and does not execute on the OpenVINO GPU plugin.
  - `NEMO_COMPANION_DEVICE=CPU` and `NEMO_GPU_MEM_LIMIT_MB` for cards that cannot hold the NeMo model, the companion and CUDA vocal isolation at once (8 GB measured insufficient). A batch that runs out of device memory is retried one chunk at a time on the same device before the engine gives up the GPU.
  - A smaller companion `ASR_MODEL` (e.g. `Systran/faster-whisper-small`) speeds up language detection where the companion runs on the CPU, at the cost of detection accuracy.

Invalid explicit `ASR_ENGINE` values fail startup with a validation error listing supported values.

### large-v3-turbo on the CPU

With `ASR_MODEL` unset, a host whose ASR runs with `FASTER-WHISPER` on the CPU uses `large-v3-turbo` (CTranslate2 int8) instead of `large-v3`. That covers a CPU-only host, and the Intel image on a host without an Intel GPU. Its weights go into their own cache directory (`whisper-turbo`), downloaded at startup like the default. CUDA hosts, INTEL-WHISPER and any explicit `ASR_MODEL` are unchanged.

**Measured on dev01's CPU** (4 cores, SRT requests at the defaults, human subtitles as the reference; `all-fixes-12c78a6`, show R on `all-fixes-b8dc3b8`):

| title | WER, large-v3 → turbo | spoken lines kept | time (quiet machine) |
| --- | --- | --- | --- |
| Show R | 0.177 → 0.173 | 413 → 410 of 455 (−0.7%) | 553 s → 166 s |
| Show A | 0.112 → 0.113 | 312 → 307 of 371 (−1.3%) | about 3x faster |
| Show B | 0.164 → 0.155 | 456 → 451 of 518 (−1.0%) | about 3x faster |
| Show K | 0.151 → 0.158 | 455 → 448 of 474 (−1.5%) | about 3x faster |
| Show S | 0.135 → 0.142 | 517 → 509 of 582 (−1.4%) | about 3x faster |

- **Speed:** large-v3 spends most of its CPU time in the decoder (about 80%, estimated from the two runs). turbo's decoder has 4 layers instead of 32, and its encoder is the same.
- **WER** stays within +0.007 on every title.
- **The cost:**
  - turbo keeps 1.0–1.5% fewer spoken lines on four of the five titles;
  - it wrote one more lowercase stream on show A and two on show K;
  - it wrote one more line where the human subtitle has nothing, on show K.
- **Why it's the default anyway:** the user chose it for the speed, with work on the CPU VAD (most of the lines all-fixes deletes against subgen) to follow.

**With a 0.3 speech threshold (the default with turbo since 2026-12-15).** Where turbo is the default and `VAD_THRESHOLD` isn't set, FASTER-WHISPER's Silero threshold is 0.3 instead of 0.5 (`runtime.vad_threshold`). The CPU VAD study (turbo, the same five titles, one image, `all-fixes-12c78a6`; turbo runs repeat byte for byte there) tried 0.35, 0.3, 0.3 with 1000 ms silence, and no VAD; 0.3 was the best with the VAD on. Against today's large-v3 at 0.5:

| title | WER, large-v3 + 0.5 → turbo + 0.3 | spoken lines kept |
| --- | --- | --- |
| Show A | 0.112 → 0.106 | 312 → 325 of 371 |
| Show B | 0.164 → 0.160 | 456 → 460 of 518 |
| Show R | 0.177 → 0.148 | 413 → 426 of 455 |
| Show K | 0.151 → 0.153 | 455 → 452 of 474 |
| Show S | 0.135 → 0.143 | 517 → 526 of 582 |
| total / mean | 0.148 → 0.142 | 2153 → 2189 of 2400 |

Lines in silence stay at 6 and orphan text falls from 20 to 13. Deletions fall by 12% against turbo at 0.5, short of the third the study looked for; the rest of the gap to subgen is the subject of the gap re-check work.

- **Opting out:** set `ASR_MODEL=Systran/faster-whisper-large-v3` to keep large-v3 (and with it the 0.5 threshold), or `VAD_THRESHOLD` to choose the threshold.

## 🗣 Transcription Tuning

### Initial Prompt

`INITIAL_PROMPT` gives the decoder context for the beginning of the audio. It is empty by default:

```yaml
environment:
  - INITIAL_PROMPT=Notes from the cardiology ward. Tachycardia, stent, troponin.

```

**It only guides 30 seconds at a time:** with `FASTER-WHISPER` the first 30 seconds of a file, with `INTEL-WHISPER` the first 30 seconds of
each part the audio is decoded in (`INTEL_ASR_CHUNK_DURATION`, five minutes by default). So it helps with short recordings on one subject.
It doesn't get a film's names right, because most of the film is decoded without it.

It applies to every request that brings no prompt of its own, so keep it to what fits all of them and write it in the
language of your files. A request's own `initial_prompt` replaces it. Speech in a language other than the file's is decoded without it.

### VAD Filter

The `vad_filter` parameter (default: `true`) enables Voice Activity Detection to suppress silence and reduce hallucinations. You can disable it per-request with `vad_filter=false` if you need timestamps for silent segments.

**faster-whisper's speech padding (`VAD_SPEECH_PAD_MS`).** faster-whisper pads each speech region by its own default, 400 ms, before decoding. It gets `VAD_SPEECH_PAD_MS` only when that is set; unset, nothing changes. The same setting also sets INTEL-WHISPER's padding (default 500 ms, see [Intel segment timing](#intel-segment-timing)), so setting it changes both engines. Measured on the CPU (five episodes, turbo at the CPU defaults, scored against human subtitles, 2026-12-15 and 16), and kept as an option rather than a default.

**A CPU accuracy setting: `VAD_SPEECH_PAD_MS=1200`.** faster-whisper on the CPU drops more quiet speech than subgen does (it misses about one and a half times as many words). A wider pad keeps more of it. With the CPU's word-based layout on, as by default:

| | WER (mean per title) | spoken lines kept, of 2400 | lines starting within 0.2 s | lines over silence |
| --- | --- | --- | --- | --- |
| default pad (400 ms) | 0.141 | 2246 | 51.7% | 3 |
| `VAD_SPEECH_PAD_MS=1200` | 0.131 | 2260 | 48.1% | 2 |

In the pad study without the word layout, 1200 ms lowered WER on every one of the five titles and cut deletions by about a sixth. The costs are line starts (within 0.2 s of the human line, 51.7% falls to 48.1% in the table above) and time: those runs took about 1.6 to 1.9 times as long, measured with other work running, so the figure is indicative only. 800 and 900 ms are worse than either, with about twice as many lowercase streams. On INTEL-WHISPER this setting also replaces its own 500 ms padding, which hasn't been measured at 1200.

**large-v3 on an NVIDIA card keeps `VAD_THRESHOLD=0.5`.** On an RTX 5080 (six titles with vocal isolation, 2026-12-23), 0.3 kept 51 more spoken lines (3471 to 3522), but made-up lines over silence went from 9 to 19 for the same decoding time.

Known limit: an outro such as "Thanks for watching." that lasts 10 seconds or more is dropped as invented, whatever `vad_filter` says. A real one that the decoder stretched that long goes with it. That was seen once, with `INTEL_VAD_MODE=mask`.

### large-v3-turbo on an Intel GPU

`INTEL-WHISPER`'s default weights are large-v3-turbo's fp16 OpenVINO export (`OpenVINO/whisper-large-v3-turbo-fp16-ov` @ `0250c28d`), and it decodes English with a 448-token window cap on a GPU. Measured on the Arc A380 (window 9, 2026-12-16, image all-fixes-8949fbe, Bazarr-shaped SRT requests, word timestamps through the layout), nine titles against large-v3 from windows 7 (cap 224) and 8 (448). Show D is left out, because it crashed turbo's worker (below):

| | large-v3, 224 | large-v3, 448 | turbo, 224 |
| --- | --- | --- | --- |
| WER (mean, human subtitle) | 0.178 | 0.178 | 0.187 |
| deletions / insertions | 0.091 / 0.031 | 0.091 / 0.031 | 0.097 / 0.031 |
| spoken lines kept | 4587 | 4587 | 4543 |
| cue starts within 0.2 s | 51.6% | 51.8% | 51.9% |
| lines in silence / loop cues | 14 / 54 | 14 / 53 | 15 / 49 |
| time, nine titles | 2414 s | 2166 s | 676 s |

- **Text:** WER is slightly worse on seven of nine titles; the largest gaps are film D +0.021, show C +0.019 and show A +0.011. Timing and loops are no worse.
- **Speed and memory:** about 3.2–3.6× faster. The worker stayed at 1877–1987 MiB after every title at 224, and 2142 MiB after film D at 448, where large-v3 at 448 reached 6670 MiB on a 5784 MiB card.
- **The cap:** at 448 and at 224 turbo returned the same text on film D (byte-identical SRT) and on all 20 plugin windows. The windows took 90.9 s at 448 against 105.6 s at 224, and film D 224.7 s against 226.0 s. So turbo's English default is 448 on a GPU (`ENGLISH_CAP_GPU_TURBO`), large-v3's stays 224, and the CPU stays 224. Which model it is comes from the IR's `config.json` (4 decoder layers).
- **Show D:** the worker died with SIGSEGV in chunk 3 of 8, at the same point on a second try, in GenAI's word-timestamp pass ([Intel window padding](#intel-window-padding-intel_window_pad_sec)). The decode now resumes from the last kept segment instead of failing.

Turbo is fetched into `whisper-openvino-turbo` on first start (about 1.6 GB). `ASR_MODEL=Systran/faster-whisper-large-v3` keeps INTEL-WHISPER on the earlier default, large-v3 (`OpenVINO/whisper-large-v3-fp16-ov` @ `220761e6`, in `whisper-openvino`). `ASR_MODEL=Systran/faster-whisper-medium` loads medium (`OpenVINO/whisper-medium-fp16-ov` @ `eddc8397`, in `whisper-openvino-medium`). It isn't measured on a card yet, so it runs with large-v3's token cap (224 for English) and word lead (0.17 s).

These three folders belong to the server. When a model in one of them is damaged and a download made the folder (Hugging Face's records are in its `.cache/huggingface`), it's deleted and fetched again. That includes a copy you downloaded there yourself, so keep your own exports in a folder with another name and point `ASR_MODEL` at it.

**Turbo can't translate.** It was trained to transcribe only; asked to translate, it returns the source language. So a translate request (`task=translate`, `/v1/audio/translations`) on a unit running turbo, here or the faster-whisper CPU default, runs on large-v3: the unit's engine is unloaded, large-v3 is loaded for the request (fetched once into its own cache directory: the OpenVINO export pinned to a revision, the CTranslate2 weights from `Systran/faster-whisper-large-v3`), and turbo is loaded back afterwards (`TRANSLATE_WITH_LARGE_V3`, on by default; `modules/inference/runtime/translation_swap.py`). It costs two model loads around a large-v3 decode. With the swap off, or on an engine without one (the NeMo engines' companion), the request gets HTTP 400 with a message saying so.

### Centre channel on surround audio (`CENTER_CHANNEL`)

Film mixes put the dialogue in the centre channel (FC) and the score and effects around it, and the mono downmix mixes them back over the speech. So a surround track is decoded from FC alone: `pan=mono|c0=FC` for the decoder's 16 kHz input, and FC on both sides for vocal isolation's input (`modules/core/center_channel.py`). The layout is probed per file, and only one with FC and at least two other channels counts: 3.0 and up, 5.1, 7.1, and the 5.1 or 7.1 bed that TrueHD and E-AC-3 JOC (Atmos) decode to. With no stream mapped, it reads the stream ffmpeg would pick (a default one, else the widest) and maps that stream, so the stream probed is the stream decoded; a start-delay correction runs before the pan. Stereo has no FC, and `pan=mono|c0=FC` on it is silence with no error, so stereo is never touched, nor are mono, unknown layouts or a probe that fails. It needs the source file or an encoded upload. Bazarr with "Pass video filename to Whisper" on sends the file's path (`video_file`), and the server decodes the source itself, so it applies. Bazarr's default upload is raw mono PCM (`encode=false`), already downmixed, so it can't. The plugin's audio windows and local paths also qualify.

Some concerts have next to nothing in the centre, so they keep the downmix. In a source of 10 minutes or more, 12 windows of 10 s spread over the file are checked, and the centre counts as empty when it is 20 dB or more under the louder front channel in more than half of them. Windows where the fronts are quiet too don't count. The check stops once half of the windows have a live centre, so most films need six.

These numbers come from audio with the centre channel extracted ahead of time, not from the in-pipeline decode this setting turns on. Against the downmix:

| | WER | deletions | spoken lines kept | lines in silence | time |
| --- | --- | --- | --- | --- | --- |
| CPU, faster-whisper, 3 titles (2026-12-15) | 0.134 → 0.128 | 0.047 → 0.037 (−21%) | 1303 → 1315 of 1427 | 4 → 10 | – |
| Arc A380, turbo, same 3 titles (2026-12-16) | 0.133 → 0.118 | 0.049 → 0.042 | 1335 → 1346 | 1 → 3 | +13% |

Lines over silence went up a little (4 to 10 on the CPU, 1 to 3 on the A380), against 12 and 11 more spoken lines kept. It's on by default for those lines.

The titles are show S (E-AC-3 5.1(side)), show A (AAC 5.1) and show K (AAC 5.1).

The shipped path was measured on 2026-12-17 on the Arc A380 (commit 5f0e9ef, vocal isolation on), with each file's 5.1 track uploaded and then a mono mix of it:

| | WER, mono → centre | spoken lines kept | sung lines kept | lines in silence |
| --- | --- | --- | --- | --- |
| A crime drama episode | 0.134 → 0.130 | 798 → 806 of 857 | 24 → 14 of 43 | 0 → 6 |
| A hospital drama episode | 0.117 → 0.119 | 1073 → 1085 of 1145 | – | 1 → 8 |

It keeps more spoken lines and fewer sung ones, since songs sit mostly in the side channels. The extra lines in silence read like background radio and crowd talk that the subtitles leave out.

### Intel VAD mode: mask or compact (`INTEL_VAD_MODE`)

On `INTEL-WHISPER`, with `vad_filter` on, `compact` (the default) joins the speech regions with `INTEL_COMPACT_GAP_SEC` of silence between them, decodes that, and maps the times back. `mask` zeroes everything outside the speech regions and decodes the full timeline.

#### The default: compact with a looser speech detector (`INTEL_VAD_THRESHOLD=0.3`)

Since 2026-12-14 INTEL-WHISPER uses `compact` together with `INTEL_VAD_THRESHOLD=0.3`, its own Silero threshold for a request's speech detection: the mask, region splitting, the decode of each gap clip, resume and the speech check. Finding the gaps uses `LD_VAD_THRESHOLD`, as before. Other engines keep `VAD_THRESHOLD` (0.5), and a deployment that set `VAD_THRESHOLD` keeps that value on INTEL-WHISPER too unless it also sets `INTEL_VAD_THRESHOLD`.

**Measured** on an Arc A380 (large-v3 fp16, greedy), ten titles (6.85 h), Bazarr's request (`language=en`, SRT), one run each. The combination was run twice, on all-fixes-b8dc3b8 and on all-fixes-d2a48c6 (v1.6.0 merged), with byte-identical output:

| | mask, 0.5 (before) | compact, 0.5 | mask, 0.3 | compact, 0.3 (default) | subgen large-v3 |
| --- | --- | --- | --- | --- | --- |
| WER vs human subtitles | 0.219 | 0.210 | 0.213 | **0.191** | 0.167 |
| deletions | 0.121 | 0.119 | 0.104 | **0.096** | 0.046 |
| WER vs Parakeet (8 titles) | 0.146 | **0.134** | 0.167 | 0.146 | 0.199 |
| spoken lines kept, of 6136 | 5161 | 5209 | 5283 | **5370** | 5640 |
| sung lines kept, of 254 | 43 | 53 | 55 | **63** | 172 |
| lines in silence (no human cue, no Parakeet word) | 5 | **1** | 42 | 15 | 169 |
| × real time | 0.101–0.112 | 0.092 | 0.102 | 0.093–0.094 | 0.282 |
| line starts within 0.2 s of the human cue (mean per title, show T left out) | **54.6%** | – | – | 50.8% | 45.3% (turbo 40.9%) |
| line starts more than 1 s off (same) | **5.9%** | – | – | 7.0% | 10.6% (turbo 10.8%) |

- **What it gains.** The looser detector lets quiet, narrated and music-backed speech reach the decoder, and compact's joining keeps most of the background noise it also lets in out of the transcript: 0.3 alone added 37 lines in silence (27 of them in film D), with compact 10. Compact also ends the decoder loops mask mode fell into over real dialogue (show A: three "I'm sorry." loops of 20–60 s, each hiding the lines under it).
- **What it costs: line starts.** Starts within 0.2 s fall from 54.6% to 50.8%, and starts more than 1 s off rise from 5.9% to 7.0% (mean per title; weighted by cues, 53.1% → 50.9% and 6.1% → 6.9%). It hurts most on dialogue-heavy TV: show A 62% → 52% within 0.2 s, show U 52% → 39%, show B 56% → 48%, show D 50% → 46%. It is even or better on film D (47% → 50%), show R, show S, show C and show K. Both stay ahead of subgen's starts (45% and 41% within 0.2 s).

**Confirmed in window 7** (2026-12-15, the A380, ten titles, SRT): compact + 0.3 with the lowercase-stream and loop re-decodes against the defaults before them (mask, 0.5):

| title | WER | spoken lines kept |
| --- | --- | --- |
| Show A | 0.162 → 0.095 | 323 → 344 of 371 |
| Show B | 0.145 → 0.135 | 458 → 477 of 518 |
| Show R | 0.170 → 0.146 | 422 → 434 of 455 |
| Show K | 0.132 → 0.129 | 454 → 460 of 474 |
| Show T | 0.190 → 0.174 | 293 → 297 of 332 |
| Show U | 0.375 → 0.301 | 357 → 409 of 504 |
| Show S | 0.160 → 0.158 | 525 → 538 of 582 |
| Show D | 0.149 → 0.146 | 825 → 829 of 870 |
| Show C | 0.237 → 0.196 | 391 → 421 of 521 |
| Film D | 0.316 → 0.271 | 1113 → 1207 of 1509 |

- **Also better:** lowercase streams 7 → 0 and run-on cues 80 → 42 over the ten titles.
- **Two misses, measured and accepted:**
  - **Film D, 47:00:** one 30 s window is a dropout against the defaults. It's a known speech-detector miss over music, which compact + 0.3 moves rather than causes; the run without re-decodes had two there.
  - **Show D, 14:10:** one line matches three words of the style text ("that I don't"). It's in the run without any re-decode too, so it's ordinary speech, not an echo.

- **To keep the old behaviour:** `INTEL_VAD_MODE=mask`, `INTEL_VAD_THRESHOLD=0.5` and `INTEL_LOOP_REDECODE=false`.

#### Compact alone, first measurement

Measured on an Arc A380 (large-v3 fp16, greedy; image all-fixes-4c261f0, compact with a 1.0 s gap), each file run once per mode:

| file | reference | WER, mask → compact | sung lines kept, mask → compact | starts, mask → compact |
| --- | --- | --- | --- | --- |
| Show A (tuning episode) | Parakeet | 0.141 → 0.097 | – | >5 s off: 2 → 1; median 0.121 → 0.121 s |
| Film D | Parakeet | 0.175 → 0.151 | – | >5 s off: **6 → 14**; median 0.123 → 0.120 s |
| Show T | broadcast captions | 0.214 → 0.186 | 16 → 24 of 54 | within 0.2 s of the caption: 9% → 10% (captions trail the audio) |
| Show R | SDH | 0.170 → 0.169 | 0 → 2 of 12 | within 0.2 s: **60% → 51%** |
| Show U | roll-up captions | 0.375 → 0.368 | 17 → 22 of 107 | within 0.2 s: **52% → 38%** |

In these samples compact transcribed as well or better and kept more sung lines than mask (both modes still miss most sung lines), and its gap and tail rules hold show A's starts. On other material its line starts are less exact: film D has more lines starting far too early, where a line opens inside a noise-only region joined in front of the speech, and show R and show U have fewer starts within 0.2 s. That is why `mask` stayed the default until the measurement above, which ran compact with the 0.5 s gap and the looser detector.

### Intel beam search (`INTEL_GPU_BEAM_SEARCH`)

With openvino-genai 2026.5.1, `INTEL-WHISPER` runs beam search (`ASR_BEAM_SIZE`, default 5) on an Intel GPU; on 2026.3.1 every request failed. It is off by default. Measured on an Arc A380 (large-v3 fp16, mask mode, image all-fixes-13b5c53 with the loop guards on), each file run once:

| file | reference | WER, greedy → beam | line starts after a pause, p90 / more than 5 s off | time |
| --- | --- | --- | --- | --- |
| Show A | human subtitle / Parakeet | 0.162 → 0.123 / 0.141 → 0.110 | 0.43 → 1.04 s / 2 → 4 | 178 → 267 s |
| Film D | human subtitle / Parakeet | 0.323 → 0.304 / 0.175 → 0.163 | 0.60 → 1.13 s / 6 → 11 | 654 → 1076 s |
| Show U | roll-up captions | 0.375 → 0.396 (spoken lines kept 357 → 325 of 504) | – | 115 → 204 s |

With large-v3, beam search helps dialogue, but on the children's show it lost lines, its line starts were less exact on both films, and it took 1.5–1.8× as long. For subtitles, where timing and turnaround count, greedy stays the default; turn beam search on for dialogue-heavy material where the words matter most.

**With the default model, large-v3-turbo, it doesn't pay.** On nine titles (6 hours, the same A380, a build of 16 December, without vocal isolation) the WER against human subtitles was 0.183 with and without it. Beam search kept 39 fewer of 5,264 spoken lines, wrote 118 lines in lowercase without punctuation where the normal decode wrote none, and took 44% longer.

**Loop guards.** Beam search cannot use an active `INTEL_REPETITION_PENALTY` (OpenVINO GenAI rejects any value but 1.0 with it, including the default 1.15), and without a guard it wrote segments repeating one phrase hundreds of times (film D: 21 repeated cues; show U: "a," 220 times). `HALLUCINATION_COMPRESSION_RATIO` (default 4.0) drops those segments; the loops compressed 26–44 times, no real line went above 2.83, and repeated phrases said twice within 30 s kept both copies as often as greedy did (97% / 93% / 69%).

`INTEL_BEAM_NO_REPEAT_NGRAM_SIZE` is not recommended. At 3 and 5 it blocked real repeats (two-word phrases said twice; both copies kept fell to 71–91% on show A), respelled a repeated name (one letter short), and where beam search would have looped over silence it wrote a different invented line every two seconds instead ("I don't know anything.", "I don't know why you're here."), which no repeat filter catches: text in silence on show A rose from 4 to 18–19. Leave it at 0.

### Intel window token cap (`INTEL_MAX_NEW_TOKENS_EN`)

OpenVINO GenAI decodes long audio one 30 s window at a time, each its own generation, so `max_new_tokens` caps each window. Whisper's own limit is 448. A window that loops (the same phrase over and over, or an unclosed run of timestamp tokens) goes on to the cap, and with word timestamps the worker keeps the GPU memory that run needed ([openvino.genai#5263](https://github.com/openvinotoolkit/openvino.genai/issues/5263)). `INTEL_MAX_NEW_TOKENS_EN` caps English requests. Its default follows the model: 224 for large-v3 on every device (for one day, 2026-12-15, it was 448 on a GPU, until window 8 below), and for large-v3-turbo 448 on a GPU and 224 on the CPU ([large-v3-turbo on an Intel GPU](#large-v3-turbo-on-an-intel-gpu)); `INTEL_MAX_NEW_TOKENS` (default 448, no cap) caps every other language and requests whose language isn't known before decoding.

Measured on CPU with a test script that drives the engine directly, since a server cannot be configured to run this engine on a CPU (dev01, 3 cores, whisper-large-v3 fp16, greedy with word timestamps and `INTEL_REPETITION_PENALTY` 1.15, image all-fixes-0cda60b), each cap in a fresh process, on 17 English film clips, a synthetic English clip, and synthetic Russian at twice normal speed (60 s of speech per window, a stress case):

| | 448 | 256 | 224 |
| --- | --- | --- | --- |
| 17 film clips + synthetic English: transcript | – | identical on all 18 | identical on all 18 |
| film clips: most text tokens in one window | 150 | 150 | 150 |
| looping clip (c33): tokens generated / time / process growth | 779 / 97 s / +1166 MiB | 587 / 66 s / +416 MiB | 555 / 62 s / +240 MiB |
| 2× Russian: text tokens per window | 334 / 37 / 257 / 336 / 39 | truncated | truncated, re-sought into 6 windows |
| 2× Russian: words out / WER against its script | 358 / 0.25 | 203 / 0.46 | 426 / 0.34 |

The looping clip's runaway tokens never reached its text, so the cap only cut the time and memory they cost. Dense speech does need more than 256: Russian, with more tokens per word in Whisper's vocabulary, filled 336 in a window, and the truncated windows lost words (256) or repeated garbled text (224). Fast speech in other token-heavy scripts would hit the same limit, so the cap applies to English only by default.

These are CPU figures with one looping clip.

**On the Arc A380 (window 7, 2026-12-15) 224 cost time on most English windows**, not just looping ones. Item 7's 20 plugin-style windows (120 s, JSON, word timestamps), twice each, server active time on the 12 windows that neither crashed nor followed a worker restart on the old build:

| image | English cap | active time |
| --- | --- | --- |
| all-fixes-0f56c18 (before the cap) | none | 402.9 s |
| all-fixes-5bd2aab | 448 | 417.6 s |
| all-fixes-5bd2aab | 224 | 453.1 s |

Between 448 and 224 alone (the same image, no crashes), all 20 windows compare: 702.4 s against 754.5 s over both passes (+7.4%). 16 of the 18 windows with speech were 4–25% slower at 224; the other two (show D 1400 −22%, show C 1100 −0.3%) are windows the old build crashed on. The text was identical on 19 of the 20; the 20th is show C 1100. Why a cap the windows never reach costs time isn't known. So the English default went to 448 on a GPU on 2026-12-15, under the rule below, and the rule tripped in its first run (window 8). For large-v3 it's back at 224 on every device; large-v3-turbo, the INTEL default since window 9, gets 448 on a GPU. A value set in `INTEL_MAX_NEW_TOKENS_EN` wins on any device and model.

**What covers the loop memory now:**

- **Fewer loops:** compact mode ends the decoder loops mask mode fell into over dialogue (see "Intel VAD mode" above).
- **Memory released after the request:** the worker's GPU memory recycle (`INTEL_WORKER_GPU_MEM_LIMIT_MB`, 5500 MiB on the A380) rebuilds the pipeline after a request that left it above the limit and at least 256 MiB above its lowest reading since load.
- **The text:** the loop re-decode (`INTEL_LOOP_REDECODE`) and the repeat filter handle what a loop writes.
- **Not covered:** none of these limits the memory a loop takes while its own request is still running. That's what 224 did.

**The rule for the first GPU run at 448:** the ten-title SRT run of window 7 is repeated in the same order after a restart, and the worker's GPU memory and recycles are compared title by title on show A, show C and film D. At 224, the worker's reading after each request was 4784, 5151 and 5677 MiB, with one recycle after film D, identical in both window 7 runs. The English default goes back to 224 if any of these happens on those titles:

- a reading more than 300 MiB above the same title's at 224;
- a worker death or a GPU out-of-memory error;
- more recycles than at 224.

The readings are taken after each request; the service doesn't record a peak during one.

**Window 8 (2026-12-15): the rule tripped, so the default is 224 again.** The same ten titles in the same order on all-fixes-0d43816 (448 on the GPU), against window 7's run at 224:

| | at 224 (window 7) | at 448 (window 8) |
| --- | --- | --- |
| worker GPU memory after show A / show C / film D | 4784 / 5151 / 5677 MiB | 4784 / 5151 / **6670** MiB |
| recycles | 1 (after film D) | 1 (after film D) |
| spoken lines kept, WER | the same on all ten titles, WER within ±0.001 | (as at 224) |
| active time, show A / film D | 189.4 / 770.8 s | 168.6 / 709.9 s (8–14% less per title) |

Film D left the worker at 6670 MiB, 993 MiB above its reading at 224 and past the card's 5784 MiB, so the rule (more than 300 MiB above) took the GPU default back to 224. The per-device default stays in the code (`intel_tokens.ENGLISH_CAP_GPU`), so a later GPU value is one constant. **Worth revisiting** once something limits a loop's memory while its own request runs, an in-request memory guard: 448 would then buy back the 8–14% with the same text.

Both settings are read at startup, so other values can be tried with a restart.

### In-request memory guard (`INTEL_TOKEN_GUARD`)

At 448 tokens per window a looping window can take the worker past the card during its own request: in window 8 on the A380, film D left the worker at 6670 MiB, against 5151 before it and the card's 5784. The recycle between requests can't stop that, because it acts after the request. With word timestamps, OpenVINO GenAI keeps the memory of the longest token run any one window has decoded, so the footprint is set by the worst window rather than by what came before it. A looping window at 448 probably doesn't fit a 6 GB A380 even on a freshly loaded worker; window 10 checks that. The guard's job is to keep such a spill to one chunk, and on larger cards to keep the cap at 448 only while there is room.

`INTEL_TOKEN_GUARD` (default `off`) acts only on English requests on a GPU that decode word timestamps (asked for, with `INTEL_WORD_TIMESTAMPS=true`), whose cap comes from the default. A valid `INTEL_MAX_NEW_TOKENS_EN` (an invalid one is ignored with a warning, and the guard stays on) turns it off. It decides at the start of a request, so a request whose language is auto-detected (known only after its first chunk) isn't guarded; Bazarr and the plugins name the language.

- **Before each chunk** (one `generate()` call, about 300 s): `speed` sets 448 tokens per window. `bounded` sets 448 while the card has `INTEL_TOKEN_GUARD_LOOP_MB` (1600) free above the worker's current reading, else `INTEL_TOKEN_GUARD_SAFE_CAP` (224).
- **After each chunk** but the last: if the worker's GPU reading is at or over the recycle limit and at least 256 MiB above the lowest reading this request, the pipeline is rebuilt before the next chunk. That is the recycle's own rule between requests (5500 MiB on the A380), so a worker that loads at or over the limit isn't rebuilt after every chunk. A rebuild costs a model load, estimated at 13–25 s on the A380 and measured in window 10.
- **Logged per chunk:** the cap, the GPU reading and the card, the worker's RSS, and the host's available memory and swap in use. Each rebuild logs the readings before and after.

**On the A380, `bounded` is 224:** a freshly loaded worker holds about 4283 MiB of the card's 5784, leaving about 1500 MiB free, about 100 MiB short of the 1600 that `bounded` needs. So on the A380 `bounded` decodes exactly as today's default does, at 224. Only `speed` changes anything there: 448 per window, plus the rebuild between chunks. `bounded` matters on cards with more memory.

**A failed rebuild** (an error, or a load that leaves no pipeline) ends the worker, so its parent restarts it and the request takes the usual died-worker path. With isolation off, the error is raised instead.

**Whether the rebuild frees the memory:** on dev01's CPU, dropping the pipeline and collecting took a process from 8312 MiB (after a looping clip at 448) back to 262 MiB, and the rebuilt pipeline started at 424 MiB. On the A380 that's checked in window 10: the reading after each rebuild must fall back to near a fresh worker's.

Not measured yet. Window 10 compares `speed`, `bounded` and 224 on the ten titles: speed, readings after each title, rebuilds per title, and host memory across requests.

### Lowercase streams (`INTEL_FLAT_REDECODE`)

OpenVINO GenAI decodes every 30 s window from a fresh decoder state. A window that starts in the middle of a sentence often comes out as one lowercase stream with no punctuation, the lines of several speakers run together, like "every old boat needs paint you lent me that cup marta why have you stopped".

With `INTEL_FLAT_REDECODE` on (the default), three or more such segments in a row are decoded again as their own clip:

- starting one segment earlier, so the clip begins on a sentence;
- with a short punctuated style text added to `hotwords`, which GenAI passes to every window. Hotwords already set (by a request, say) are kept, with the style text after them.

The re-decode replaces the stream only when all of these hold:

- it has capitals and sentence punctuation;
- it keeps at least 80% of the stream's words;
- it repeats no line three times;
- it repeats no three words in a row of the style text that the original didn't have, since Whisper can echo its prompt.

Otherwise the original stays. With `FLAT_REDECODE_KEEP_WORDS` on, for both engines, the stream then keeps its words and times but takes the capitals and punctuation of the second decode, at the words both have in the same order. That includes an apostrophe the stream left out ("dont" becomes "don't"), and in rare cases a word that was right without one gets it too ("were" becomes "we're": at most one word in the 70,130 of twelve films). At least half of the stream's words have to be there, and the second decode needs capitals and punctuation, no line three times and no echo of the style text. With the setting on, a second decode also doesn't pass when it is a single segment for a stretch of 10 s or more that had several, or has no word times where the first had them. Unset or empty, the setting is on for FASTER-WHISPER, on the processor and on a card. For INTEL-WHISPER it's on for a unit whose model runs on the processor and off on a card, also when one server has both: on the A380 only one of three refused streams got its capitals. `true` or `false` counts everywhere.

The original also stays when the re-decode fails, when the stream's last segment has no end time (the clip would stop short), and on a request whose language is still being detected (its first chunk), since a short clip could detect another language. Words are matched with Unicode case and counted per occurrence.

**Measured on the A380** (window 6, the defaults with and without the switch, show A, show C and film D):

| title | lowercase streams (cues) | WER | spoken lines kept | prompt echoes |
| --- | --- | --- | --- | --- |
| Show A | 0 → 0 | 0.161 → 0.155 | 325 → 327 of 371 | 0 → 0 |
| Show C | 2 (6) → 0 | 0.237 → 0.242 | 392 → 393 of 521 | 1 → 1 |
| Film D | 1 (4) → 0 | 0.316 → 0.314 | 1117 → 1121 of 1509 | 1 → 1 |

- **Under `INTEL_VAD_MODE=compact` with `VAD_THRESHOLD=0.3`** (more streams): show A lost 2 streams of 16 cues, film D 1 of 5, at the same WER.
- **Cost:** on dev01's CPU, with nothing else running, wall time rose by 0.9% on show A and 1.7% on film D.
- **Caveat:** the A380 "on" runs also had two other re-decodes on (loops and skipped windows). Streams are only touched by this one, but the WER and lines-kept changes are the three together.
- **The other two at the time:**
  - The loop re-decode then left a 20-segment loop on film D at the defaults, and its show A run collapsed a new 13-segment one. Its guard against a re-decode that loops itself came after; it's on by default since window 7 (see "Decoder loops" below).
  - The skipped-window re-decode also wrote songs the decoder had skipped, and one repeated line, and still lacks a check that skips sung spans. It isn't on by default.

### Lowercase streams on FASTER-WHISPER (`FW_FLAT_REDECODE`)

faster-whisper on the CPU writes the same failure, less often: a run of segments in one lowercase stream. With `FW_FLAT_REDECODE` on (the default), three or more such segments in a row are decoded again as their own clip, as above. Each must have at least three words containing letters, at least one lowercase letter, no capitals, and none of `. , ! ? ; :`. The re-decode reads only that span of the audio, keeps the request's own prompt (the style text goes after it), and replaces the run only when it passes `INTEL_FLAT_REDECODE`'s tests and adds no more than 20% words. A run longer than 45 s stays as it is, except with `FLAT_REDECODE_KEEP_WORDS` (below), and from that point it is passed on as it comes rather than held. In a file with several languages, where each is decoded by its own clips, a run that crosses a gap between two of them also stays as it is: another language may have been taken out there. That's known only when the run ends, so its segments are held until then, up to the same 45 s. No run in any other decode by clips is replaced across such a gap either, so none in a request without a language or in the rest after a pause: a second decode over several clips could lose a line. An auto-language request uses faster-whisper's detected language when its probability is at least 0.5; below that the streams are left alone.

With `FLAT_REDECODE_KEEP_WORDS` on, as it is here by itself, a run whose second decode doesn't pass takes its capitals and punctuation, as described above.

Most lowercase lines are in runs longer than 45 s. With the setting on, an English one is decoded again too, in pieces of whole segments with at most 45 s of speech each, and so are one or two lowercase segments with 10 s of speech or more, because one segment can hold a whole 30 s window, and a short run across clips with only silence between them. A piece never replaces words, it only gives them its capitals and punctuation. The pauses in a piece are left out, as they are for the whole file. A word and the pause after it count as 1.5 s of speech at most; without word times a segment counts whole. A piece with fewer than 1.8 words in a second of speech stays as it is (songs and slow single lines cost the most for the fewest lines), and all pieces of one file have at most 15% of its length in speech. One full piece of 45 s is let through in any file, because 15% of two minutes is 18 s, less than any such piece has. So a two-minute file in lowercase can have 45 s decoded again, over a third of it. After each pause for a priority request what is left gets a limit of its own, so with several pauses it can be more than 15% in all. In other languages, in a file with several languages, and with `vad_filter=false` in a request that names its language, a long run stays as it is: the style text is English, long runs weren't measured in other languages, and without the VAD a piece would hold every pause. So does a short run across clips there, and one with fewer than 1.8 words in a second. With the setting off, all of these stay as they are.

What that gives and costs (large-v3-turbo on dev01's CPU, `FLAT_REDECODE_KEEP_WORDS` off against on, 2.3's code at 38fd31c5):

- **Twelve films, 15.6 hours**, laid out by that code over saved decodes: 267 lines in lowercase stretches of three lines and more instead of 915. A line whose only capital is the word "I", or whose only point is the one after "mr", counts as lowercase here. The repair itself takes a segment with either of them for a normal one, and 194 of the 267 are in stretches with such a line. 1,589 of the reference's lines leave the screen more than 0.5 s before they should instead of 1,560, because a sentence that now ends with a full stop can end its line. 76 pieces were decoded again.
- **Time, two episodes through the server** (cores 4–7, other work on the other cores, off and on twice each). The files that decide this are the same at 2e8b7f84, where it was measured:

  | episode | off | on | pieces | cost |
  | --- | --- | --- | --- | --- |
  | show A (36.8 min) | 146.1 / 136.3 s | 157.6 / 157.4 s | 4 | +11.5% |
  | show S (30.9 min) | 199.0 / 198.7 s | 227.0 / 227.3 s | 4 | +14.2% |

  Both have more pieces in an hour than the twelve films (6.5 and 7.8, the films 4.9). In the films the second decodes took 8.9% of the first pass, from nothing to 23.3% by film. The server's subtitles were the same as the ones laid out from saved decodes, both times.

- **On a card** (large-v3 on an RTX 5080, version 2.3.0, vocal isolation, twelve English films, the first 50 minutes of each, off against on with `FW_EARLY_STOP_SEARCH`, which found nothing to add there):

  | | off | on |
  | --- | --- | --- |
  | lowercase lines, of about 7,500 | 1,165 | 449 |
  | of them in stretches of three lines and more | 998 | 238 |
  | places where a sentence ends inside a line without a mark | 998 | 487 |
  | words that differ, of 49,909 | | 0 |
  | the reference's lines that leave the screen more than 0.5 s early, of 8,376 | 922 | 968 |

  88 pieces were decoded again. That took about 12 s for each hour of film, where a film took 146 s.

Five titles on dev01's CPU (large-v3-turbo, SRT), off against on:

| title | WER | spoken lines kept | lowercase streams | run-ons |
| --- | --- | --- | --- | --- |
| Show A | 0.113 → 0.113 | 307 → 307 | 4 → 4 | 9 → 9 |
| Show B | 0.155 → 0.153 | 451 → 451 | 1 → 0 | 26 → 26 |
| Show R | 0.173 → 0.171 | 410 → 413 | 2 → 0 | 7 → 5 |
| Show K | 0.158 → 0.159 | 448 → 448 | 2 → 1 | 12 → 12 |
| Show S | 0.142 → 0.142 | 509 → 509 | 1 → 0 | 21 → 19 |
| total | | 2125 → 2128 | 10 → 5 | 75 → 71 |

- **Re-decodes:** 6, all accepted. Nothing was dropped or added in silence, and there were no prompt echoes.
- **Not reached:** show A's four streams don't meet the trigger, and its output is byte-identical.
- **Time** (dev01, cores 4–7, nothing else running, the CPU defaults; off and on twice each, alternating):

  | title | off | on | re-decodes | cost |
  | --- | --- | --- | --- | --- |
  | Show A (36.8 min) | 132.2 / 129.9 s | 137.8 / 137.1 s | 1 (a 44 s stream) | +4.9% |
  | Show R (23.1 min) | 170.9 / 165.1 s | 177.6 / 178.1 s | 3 | +5.9% |

  The cost is the re-decodes doing their job, about 3 s per stream, and they were the same in both rounds. The check's own overhead with nothing to re-decode is +1.5% (an earlier run with a trigger that never fires), under the 3% bar for a default.

### Windows that end early (`FW_EARLY_STOP_SEARCH`)

faster-whisper decodes 30 seconds at a time. Sometimes five versions of one short first line win over the longer text of the whole window, although that one has the better score. The window then ends on that line, and the rest of its 30 seconds is skipped as if it were silence. A scene can go missing that way.

With this setting on, a window that ends 8 s or more before its sound does is searched again with more patience. When the longer text scores better and the model was sure of its words (0.70 or more on average), its lines behind the stop are added. The lines that are there stay as they are.

**Where it's on.** Unset or empty, it's on for large-v3-turbo on the processor, where it was measured. It's off on a card and for other models until there are numbers for them. The second search always uses five candidates, also with `ASR_BEAM_SIZE=1`. INTEL-WHISPER never does it, it has a repair of its own (`INTEL_HOLE_REDECODE`). `true` or `false` counts for every unit and model. The log says it once for each model that is loaded, with the reason, in a line with `FW_EARLY_STOP_SEARCH is on` or `is off`.

turbo is known by the layers in the model's `config.json`, or by "turbo" in the name of the model or its folder when the file doesn't state them. A model of your own that is turbo under another name needs `true`.

**Measured** (large-v3-turbo on dev01's processor, 88 films and 16 episodes in English, the first 50 minutes of each, compared with human subtitles, cae47779, the searching code of 2.3):

- 55 windows ended early, all in films. 15 of them, in 14 films, got lines back, 99 in all.
- 93 of the 99 are really said or sung there (32 are sung). 3 were made up and 3 stood there twice.
- No line that was there before was lost.
- The second searches took 1.0% of the time of the first ones, and 10.4% in the film with the most of them.

A word at the start of an added line could stand alone, long before the rest of its line, when a silence was cut out between them. 2.3 puts it back to its line. One of the 3 made-up lines was such a word.

**On an RTX 5080** (30 December 2026, large-v3, e21ef491, an episode of 54 minutes and the first 57 minutes of a film): 3 windows were searched again, and one of them gave 2 lines. One is really said there. The other is a single word 38 s before it that isn't said there. No other line changed. The decode took 3.7% and 1.6% longer. Two titles are too few for a default on cards.

### Decoder loops (`INTEL_LOOP_REDECODE`)

OpenVINO GenAI sometimes loops inside a window: one short line written six or more times in a row ("I'm sorry." on show A, a misheard lyric over a song in film D). The repeat filter keeps one copy, so whatever was said under the loop is lost.

With `INTEL_LOOP_REDECODE` on (the default), six or more identical segments in a row, each closed (not the window's open-ended last segment) and 2 s or less, are decoded again as their own clip, with the lowercase-stream re-decode's style text in `hotwords`. The re-decode replaces the loop only when all of these hold:

- it has more distinct words than the loop;
- it isn't a loop itself: no line more than 3 times, fewer for short loops;
- it doesn't echo the style text.

Otherwise the loop stays, and the repeat filter collapses it as before.

**The guard on repeats.** Halving the loop's repeat count wasn't enough. On dev01's CPU, at the defaults, a 28-segment "I'm sorry." loop on show A was replaced by a longer apology repeated 7 times, which then collapsed anyway. With the guard, that re-decode is refused. The same run found every loop the detector should: film D's 20-segment run is a song, and a 5-segment run is below the 6-segment minimum.

**Measured** on the Arc A380 (window 7, 2026-12-15) under compact + 0.3, ten titles: both re-decodes (loops and lowercase streams) against neither. They differ on two titles only, the two that had a lowercase stream or a loop left:

| title | spoken lines kept, neither → both | WER |
| --- | --- | --- |
| Show A | 341 → 344 of 371 | 0.095 → 0.095 |
| Film D | 1201 → 1207 of 1509 | 0.274 → 0.271 |

Under compact + 0.3 there are few loops left to repair; it costs nothing where there are none.

### Sung lines (`SUNG_LINES`)

A character singing in the scene belongs in the subtitle; a song on the soundtrack doesn't. With vocal isolation on, the decoder hears both, and background lyrics turn up as lines (48 extra cues in silence on film D). `SUNG_LINES=auto` (the default) finds the sung segments on requests that isolate vocals and flags them (`sung`, written `♪ … ♪`). With `SUNG_LINES_DROP_BACKGROUND=true` it also matches each sung run's voice to the people who speak in the file, keeps the runs that match and drops the ones that don't. It does nothing, and costs nothing, on a request that doesn't isolate.

**The drop is off by default** (`SUNG_LINES_DROP_BACKGROUND=false`). The voice match assumes a character's singing voice matches their speaking voice. On the eight tuning titles below it did, but on held-out musicals it didn't, and the rule dropped their songs. Measured on the Arc A380 (isolated requests, the drop on):

| title | sung segments | kept as scene singing | dropped as background |
| --- | --- | --- | --- |
| Film AJ (musical) | 311 | 5 | 289 |
| Film AK (musical) | 281 | 63 | 188 |
| Film AL (soundtrack songs) | 158 | 57 | 58 |

No `SUNG_LINES_MATCH` value fixes it. Replaying the rule on the server path's own inputs (dev01, the same thresholds otherwise), at each match bar (kept / dropped):

| title | 0.35 (default) | 0.25 | 0.15 |
| --- | --- | --- | --- |
| Film AJ: songs that should be kept | 19 / 265 | 94 / 198 | 304 / 27 |
| Show D: soundtrack that should be dropped | 0 / 32 | 23 / 14 | 38 / 4 |
| Film D: mostly soundtrack | 157 / 44 | 214 / 3 | 218 / 0 |
| Film AL: soundtrack | 98 / 44 | 118 / 37 | 162 / 0 |

At 0.25 show D already keeps most of its soundtrack while film AJ keeps a third of its songs, and at 0.15 almost nothing is dropped anywhere. Dropping a musical's songs is worse than keeping a soundtrack's lyrics with music notes, so `auto` marks and keeps them all until a better test than the voice match exists. With the drop off, the voice model isn't downloaded or run. The rest of this section describes the rule with the drop on.

**How it decides.**

1. A sound tagger (PANNs MobileNetV2, AudioSet) reads the request's audio and gives Speech and Singing for every second (`SUNG_LINES_TAGGER_STEP_SEC`). A segment is sung when log10((Singing + 0.001) / (Speech + 0.001)) is at least `SUNG_LINES_RATIO` (−0.75).
2. A speaker model (WeSpeaker ResNet34) embeds each segment's voice from the vocal stem. The segments that are confidently speech are clustered into the file's dialogue speakers; a voice counts as a speaker with at least 30 s of speech.
3. Sung segments less than 5 s apart form a run. The run's mean voice is compared with every speaker: at `SUNG_LINES_MATCH` (0.35) or more it is scene singing, below it a background song. Where there is nothing to compare, nothing is dropped: with no dialogue speaker in the file (under 30 s of clear speech in any one voice), or for a sung segment with under a second of voice in the stem, the segment is kept and flagged `sung` without `scene`.
4. In a background run, a segment with Speech of at least `SUNG_LINES_KEEP_SPEECH` (0.15) is somebody talking over the song, and is kept as an ordinary line. Setting it to 1 removes this guard, so the whole run is dropped.
5. A run that matches no speaker but whose segments last less than `SUNG_LINES_MIN_RUN_SEC` (6 s) in total is too little to judge, and is kept as ordinary lines, unmarked. Setting it to 0 removes this guard.

**Measured** on dev01 with the server's own modules, human subtitles as the reference and their cues standing in for segments: show U, show T and film AI for scene singing; show R, show D, film D and film AI's two soundtrack songs for background; show K and show S as episodes with no captioned songs. The vocal stems came from the server's own isolation path.

| title | sung lines found | scene singing kept | background lines dropped | spoken lines dropped | ♪ on lines a human also marks |
| --- | --- | --- | --- | --- | --- |
| Show U | 93 of 107 | 100 of 107 | – | 3 of 504 | 85 of 114 |
| Show T | 35 of 54 | 54 of 54 | – | 0 of 332 | 35 of 40 |
| Film AI | 556 of 619 | 421 of 421 | 161 of 198 | 6 of 957 | 367 of 390 |
| Show R | 12 of 12 | – | 4 of 12 | 0 of 455 | 2 of 5 |
| Show D | 65 of 80 | – | 46 of 80 | 1 of 870 | – |
| Film D | 58 of 63 | – | 8 of 63 | 0 of 1509 | 47 of 84 |
| Show K | – | – | – | 0 of 474 | – |
| Show S | – | – | – | 0 of 582 | 0 of 2 |
| **all eight** | 819 of 935 (88%) | 575 of 582 (99%) | 219 of 353 (62%) | 10 of 5683 (0.2%) | 536 of 635 (84%) |

- **Scene singing is mostly safe:** 7 of 582 lines lost, all one run in show U.
- **A short run that matches no speaker is kept, not dropped** (`SUNG_LINES_MIN_RUN_SEC`, 6 s); one that does match is scene singing as before. The voice match needs audio to judge by, and the wrong drops were short runs: a spoken "Aww." or "Mm-hmm." over music that the tagger heard as singing, in a voice the match then could not place. A soundtrack song is a long run. Measured on the same eight titles with subtitle cues as segments, and again with the cues of 13 real transcripts of the same audio (two from the A380 with isolation, subgen large-v3, and this server at defaults), each labelled by the human cue it overlaps:

  | guard | spoken lines dropped, cues | background lines dropped, cues | spoken lines dropped, transcripts | background lines dropped, transcripts |
  | --- | --- | --- | --- | --- |
  | none | 24 of 5683 | 228 of 353 (65%) | 22 of 6815 | 86 of 162 (53%) |
  | never drop a segment under 3 words or 1.5 s | 10 | 173 (49%) | 9 | 70 (43%) |
  | never drop a segment under 3 words | 10 | 193 (55%) | 11 | 75 (46%) |
  | never drop a run under 4 s | 10 | 223 (63%) | 10 | 86 (53%) |
  | **never drop a run under 6 s (the default)** | 10 | 219 (62%) | 7 | 82 (51%) |
  | never drop a run under 8 s | 10 | 219 (62%) | 4 | 81 (50%) |

  A guard on the segment saves the same spoken lines but keeps a quarter of the background lines the rule drops, because lyrics come in short pieces too; and it still dropped two of the four spoken lines the A380 run below lost (both have three words). The run guard kept all four. The lines it saves are left unmarked: 29 of them were spoken against 16 sung, so a music note on them would be wrong more often than right.
- **The known miss is a soundtrack song with characters talking over it.** Two of film D's songs run under commentary and dialogue; the talkers' voices are in the run, so it reads as scene singing and is kept, which is what happens without the rule. Songs nobody talks over separate cleanly: given the sung lines, a run's voice scored 0.08–0.33 against the nearest speaker for those, and 0.44–0.81 for character songs.
- **The spoken lines still lost** are short shouts over a loud song. Without the speech guard (and before the short-run guard) about twice as many were lost, 0.8% against 0.4%, and about 9 points more background lines were dropped.
- **Singers need clear speech elsewhere in the file.** Show T's performers mostly speak right around their songs; with that speech hidden, its songs no longer matched.
- **The voices must come from the vocal stem.** From the plain mix, the match on film AI (music under most dialogue) fell from 96% to 70%. That is why `auto` acts only on isolated requests.
- **Why a tagger:** Silero on the stem found 7–67% of sung cues, and the level of music under a voice flagged 9–30% of spoken lines. The tagger separates sung from spoken cues with AUC 0.96–1.00 per title; a 327 MB model from the same family (CNN14) did no better than the 21 MB one used.
- **Short audio is left alone** (`SUNG_LINES_MIN_AUDIO_SEC`, 600 s): a clip, or one piece of a file sent in pieces, has too little dialogue to know the speakers by. It costs one duration probe, and nothing is decoded again or loaded; only where the probe cannot read a duration is the audio decoded to measure it.
- These are cue-level figures on six titles with songs; the server judges its own transcribed segments.
- **First A380 pass** (2026-12-13, three episodes with `clean_audio=true`, before the short-run guard). Show A, with no songs: nothing marked, nothing dropped. Show R: one soundtrack lyric dropped, rightly. Show U: 6 of 376 segments dropped, among them four short spoken lines and one line the characters sing; those five are the wrong drops the short-run guard is for. Music notes: 40 of the 54 cues marked were on a line the human subtitle also marks as sung (74%), 42 counting two lyrics it does not caption there; 51 of the 54 were in show U.

**Cost.** These are the first version's numbers; the tagger is faster since 2.1 (below). Both models run on the CPU after decoding, so this adds to every request `auto` acts on (and, for the tagger, every request under `always`). Measured with the server's modules on two cores of dev01 while its other six were busy, on a 54-minute episode (show D, 671–752 transcribed segments):

| step | time | per hour of audio |
| --- | --- | --- |
| Sound tagger (a 2 s window every second, the default) | 110 s | about 120 s |
| Voice embeddings | 30–46 s | 33–51 s |
| The rule itself | under 0.1 s | – |

- Peak memory of the process was about 790 MiB with both models loaded; the decoded 16 kHz audio is 200 MiB of that, and the models themselves about 130 MiB.
- **The tagger step is a setting, `SUNG_LINES_TAGGER_STEP_SEC`.** Both steps were measured end to end on the eight titles:

  | step | tagger time on two cores | sung lines found | scene singing kept | background lines dropped | spoken lines dropped |
  | --- | --- | --- | --- | --- | --- |
  | `1.0` (default) | about 2 min per hour of audio (122 s) | 819 of 935 | 573 of 582 (98%) | 228 of 353 | 24 of 5683 |
  | `0.5` | about 4 min per hour of audio (215 s) | 814 of 935 | 579 of 582 (99.5%) | 231 of 353 | 25 of 5683 |

  Both rows were measured without the short-run guard (`SUNG_LINES_MIN_RUN_SEC=0`). The two tell sung from spoken cues equally well (AUC within 0.004 on every title); the difference is single runs whose verdict flips, the largest a seven-line run in show U.
- Both steps yield to priority requests: the tagger calls the request's preemption check after every batch of 64 windows (64 s of audio at the default step, 32 s at `0.5`), and the voice model every 50 segments.
- **Faster since 2.1.** The tagger reads 4 windows per pass, so its arrays stay in the CPU's cache, lays width and channels out as one axis for the 3x3 convolutions, and holds numpy's BLAS to one thread. On dev01, with other work on the same four cores, a 23-minute episode went from 81 s to 12 s at the server's four threads (31 s for the old code on one thread), and a 117-minute film from 127 s to 59 s against the old code on one thread. Peak memory on the episode fell by about 320 MB. On five titles (17,392 windows) no probability moved by more than 0.0000013, and every sung or tagged-speech stretch, every window's side of the sung thresholds and of a 0.5 Music level stayed the same.
- A long isolated file with nothing sung costs the tagger only: the stem is not decoded and the voice model is not loaded.
- **On the A380 host** (2026-12-13, three isolated episodes of 23–37 minutes, from the server's `[Sung]` log lines): the tagger took 35–58 s, 92–97 s per hour of audio; the voice model 21 s and 30 s on the two episodes with sung segments, 55–78 s per hour, and nothing on the one without. Under `auto` the whole step took 56–65 s, 15–21% of those requests.

**Models.** A sound tagger (21 MB) and a voice model (26 MB), kept in the model cache, pinned by sha256, and run on the CPU in numpy and ONNX Runtime; NOTICE.md has their sources and licences.

- **At startup** a model is downloaded with the others only when every request would use it: the tagger under `SUNG_LINES=always` or under `auto` on a server with `ENABLE_VOCAL_SEPARATION=true`, and the voice model there too only with `SUNG_LINES_DROP_BACKGROUND=true` (it then runs on the long requests that contain sung segments).
- **Otherwise** each is downloaded and loaded by the first request that needs it: the tagger by any request the setting acts on, the voice model only by `auto` with `SUNG_LINES_DROP_BACKGROUND=true`. That request waits for the download; if it fails, the request's lines are returned as decoded, and requests in the next 10 minutes go without the model at once rather than each waiting through its own attempts.
- `always`, and `auto` with the drop off (the default), never load the voice model; `never` loads neither.
- Both are unloaded with the engines.

#### Recovering sung lines the speech mask hides (`SUNG_LINES_RECOVER`)

On an isolated request the decoder hears only what Silero calls speech (with `vad_filter` on, the default): everything else is zeroed (INTEL-WHISPER) or cut out (FASTER-WHISPER). Silero reads much singing on a vocal stem as non-speech. On the eight titles' stems the decode mask (Silero's speech, padded, and joined with the speech around it) left out 85 of 582 scene-sung cues (15%), 34 of 107 in show U. That is a different measure from the 7–67% above, which is how many sung cues Silero itself detects as speech. With `SUNG_LINES_RECOVER` (0.1) the sound tagger runs before the decode on the requests `auto` acts on, and every second where Singing is at least 0.1 and stands at `SUNG_LINES_RATIO` or more against Speech is decoded too. The tags are then reused by the rule, so the tagger still runs once.

Only where the engine's speech VAD masks the audio (`vad_filter` on, the default): FASTER-WHISPER requests decoded by speech region (no language given, or translations) decode the clips the VAD found and ignore it, and INTEL-WHISPER decodes those requests without the mask, so nothing is hidden there. Other engines never receive the regions.

**Measured** on a test host (2026-12-13) with INTEL-WHISPER on the CPU, greedy as on the A380, on the server's own vocal stems. One run per setting; scored against the human subtitle (a cue counts when half its words are within 1 s):

| title | setting | sung cues in the transcript | spoken cues in the transcript | cues where the human subtitle has nothing |
| --- | --- | --- | --- | --- |
| Show U | off | 46 of 107 | 401 of 504 | 3 |
| | 0.1 (default) | 79 | 405 | 5 |
| | 0.05 | 84 | 411 | 5 |
| Show T | off | 39 of 54 | 294 of 332 | 7 |
| | 0.1 (default) | 40 | 297 | 5 |
| | 0.05 | 32 | 289 | 7 |
| Show R (soundtrack songs) | off | 4 of 12 lyric cues | 423 of 455 | 1 |
| | 0.1 (default) | 4 | 423 | 1 |
| | 0.05 | 10 | 415 | 1 |

- **The gain is one title.** At 0.1 show U gets 33 more sung cues (whole songs that were silent appear, and the rule keeps and marks them) and 4 more spoken ones. Show T's +1 is within the run-to-run variation below, and show R is unchanged. Nothing got worse at 0.1.
- **0.05 is too low:** show T loses 7 sung cues (39 to 32), and show R gets 6 more soundtrack lyric cues, of which the rule drops only some, and loses 8 spoken lines.
- **Unmasking moves the decode around it:** 20–34 nearby cues per title came out reworded, as the 30-second windows change. With one run each, that variation is as large as the effect on show T.
- **Cost:** decodes took 1–6% longer, from the audio no longer masked.
- **FASTER-WHISPER** (int8 on the CPU of the same host, 2026-12-14), measured end to end: the request sends the original audio with `clean_audio=true`, and the server isolates, tags, decodes and applies the rule. The numbers are after the rule:

  | title | setting | sung cues | spoken cues | cues where the human subtitle has nothing |
  | --- | --- | --- | --- | --- |
  | Show U | off | 59 of 107 | 370 of 504 | 2 |
  | | 0.1 (default) | 75 | 392 | 5 |
  | Show R (soundtrack songs) | off | 1 of 12 lyric cues | 419 of 455 | 0 |
  | | 0.1 (default) | 0 | 417 | 0 |

  The same picture as on INTEL-WHISPER: 16 more sung and 22 more spoken cues on show U, and show R within the run-to-run variation.
- **On the Arc A380** (2026-12-14), INTEL-WHISPER on the GPU at defaults with `clean_audio=true`, the eight sung titles: the same server build with the setting at 0.1, against the isolation runs of the build before it. Seven titles have that baseline (4.9 h of audio):

  | | before (b8dc3b8) | 0.1 (default) |
  | --- | --- | --- |
  | scene-sung cues kept | 85 of 161 | 121 |
  | background-song cues kept | 42 of 155 | 53 |
  | spoken cues kept | 4164 of 4726 | 4180 |
  | cues where the human subtitle has nothing | 98 | 100 |
  | wall time | 67.8 min (0.232× real time) | 60.6 min (0.207×) |

  - Show U went from 50 to 80 scene-sung cues (the CPU run above predicted 46 to 79), and show T from 35 to 41.
  - Spoken cues were lost on no title except show T (291 to 289).
  - More background-song cues are kept (show D 1 to 7, film D 41 to 46), since unmasked songs reach the decoder and the rule drops only some of them.
  - The tagger now runs before the decode, 20–100 s per title (356 s over the eight titles, about 7% of their 79 min), and its tags are reused by the rule, so it moves work the rule did anyway. The total time didn't rise in these runs: they were faster than the baseline's on every title (60.6 against 67.8 min for the seven titles). One run each, in different windows, so that comparison doesn't measure the setting's own cost.
  - Film AI (102 min), measured afterwards on b8dc3b8 as its baseline: 311 → 383 of 421 scene-sung cues, 725 → 772 of 957 spoken ones, background-song cues 20 → 13 of 198, and 6 → 3 cues where the human subtitle has nothing. The requests took 1135 s and 1129 s, but the baseline started cold, with an 8 s engine load inside it. One run each, so the times don't measure the setting's cost. Over all eight titles: 396 → 504 of 582 scene-sung and 4889 → 4952 of 5683 spoken cues.

#### Short sung runs (`SUNG_LINES_MARK_SHORT_RUN_SEC`, `SUNG_LINES_MARK_SHORT_RATIO`)

The tagger hears a shout over music as singing often enough that spoken lines got music notes (a two-word shout in film D, 9:57). Shouts come alone or in short bursts, and scene songs come in long runs. So in a run of marked lines with under `SUNG_LINES_MARK_SHORT_RUN_SEC` (default 10, 0–600) seconds of sung time, a line keeps its notes only when its Singing/Speech ratio (log10) is at least `SUNG_LINES_MARK_SHORT_RATIO` (default 0, −3 to 3): it hears at least as much Singing as Speech. Otherwise it's an ordinary line: no notes in subtitles, and no `sung` (or `scene`) flag in JSON. Only the marking changes; what is dropped as background is unchanged. `SUNG_LINES_MARK_SHORT_RUN_SEC=0` turns it off.

**Measured offline** (the rule replayed over each title's human subtitle, dev01's tags):

| titles | notes on spoken lines | notes right | sung lines with notes |
| --- | --- | --- | --- |
| the 8 tuning titles | 99 → 45 | 84% → 92% | 538 → 525 of 712 |
| 3 held out (films AJ, AK and AL) | 124 → 35 | 81% → 93% | 515 → 493 of 646 |

**Measured on the A380** (isolated requests, the setting at 10 s, both sides from the same run):

| titles | notes on spoken lines | human ♪ lines with a note |
| --- | --- | --- |
| shows U, T, R and D, films AI and D | 114 → 37 | 537 → 525 |
| films AJ, AK and AL | 85 → 19 | 117 → 107 |

### Faster vocal isolation (`UVR_PREPARE_AHEAD`)

Vocal isolation works through a film in stretches of about 6 seconds. For each one the processor does some work before and after the card's part, and the card waits meanwhile. With `UVR_PREPARE_AHEAD=true` one more thread on the processor prepares the next stretch and finishes the last one while the card works on this one. The card still has only one stretch at a time. It has no effect when the isolation runs on the processor.

Measured on 30 December 2026 with 2.3's code (e21ef491), the whole job with vocal isolation, large-v3-turbo on the A380 and large-v3 on the RTX 5080:

| | off | on | less time |
| --- | --- | --- | --- |
| Arc A380, an episode of 22 minutes | 147, 146 and 132 s | 125 s | 5 to 15% |
| Arc A380, 50 minutes of a film | 261, 257 and 244 s | 237 s | 3 to 9% |
| RTX 5080, three titles, each twice | 502 s in all | 499 s in all | no real difference |

- The voice is the same byte for byte in every run.
- The server took up to 254 MB more memory on the A380, and up to 38 MB more on the RTX 5080.
- The card took up to 64 MB more on the RTX 5080. On the A380 that wasn't measured.

It's off by default and worth trying on a slower card. The RTX 5080 isolates so fast that there's little left to gain. A weak processor and a computer with little memory haven't been measured. If your films take longer with it there, take it out again.

### Selective isolation (`SELECTIVE_ISOLATION_MUSIC`)

Vocal isolation (UVR) is the slowest stage on the A380: about 0.08 times the audio's length, or two thirds of a job's time (2.1.0, ten titles). It earns that where music sits under the dialogue, and does little in quiet scenes. With `SELECTIVE_ISOLATION_MUSIC` set (or a request's `selective_isolation`), a request that isolates vocals is tagged first, with the same sound tagger the sung lines use, now also reading AudioSet's Music class. Seconds where Music reaches the threshold are padded 2 s each side and joined across gaps of 5 s or less. Those stretches alone are cut from the isolation input, joined end to end, and isolated in one UVR call, so there's no start-up cost per stretch. The vocal stem is laid back into the 16 kHz mix at its stretches with 50 ms crossfades, and that file is decoded. No music skips UVR. Music over 90% of the file isolates it whole. Any failure falls back to full isolation, except a full disk: the whole file needs more room than the stretches, so the mix is decoded. The sung-lines pass reuses the tags. Each phase is timed in the log (`[SelectiveIso]`: tagging, cut, UVR, splice), and the same numbers go into the task's `selective_isolation` record in `/history`: threshold, stretches, isolated and total seconds, share, outcome (`stretches`, `no music`, `whole file`, `skipped: the disk is full`, or a fallback naming what failed) and the seconds of each phase that ran, including those before a failure.

Measured on the A380 with ten titles (8.2 hours, large-v3-turbo), the same requests with full isolation and with `0.5`:

| | full isolation | `0.5` |
| --- | --- | --- |
| audio isolated | 100% | 50% |
| time for the ten requests | 63 min | 43 min |
| lines that start over 0.5 s late | 78 | 96 |
| lines gone before their last word | 109 | 107 |
| spoken lines of the human files kept | 6,057 | 5,988 |
| WER (mean per title) | 14.0% | 14.3% |
| lines over silence | 31 | 17 |

It saves time, 31% here and between 5% and 57% per title, depending on how much music there is. Three of the titles, sent again one after the other to a server with nothing else to do, took 38% less. It pays with late starts, up to six more in one title. That's why it's off by default.

### Gap re-check (`GAP_RECHECK`)

Most of the spoken lines the CPU and A380 runs lose against the human subtitles sit in gaps between our lines. On the five CPU titles (turbo, VAD 0.3), 178 human cues overlap none of ours, in 95 of 559 gaps of 0.5 s or more. The gap filler can't reach them: it counts every span the decoder was handed as covered, even when nothing came back, because its looser scan invented "Thank you very much." in pauses.

With `GAP_RECHECK=true` (off by default) the gaps are checked with guards of their own instead:

1. **Candidates:** every gap of `GAP_RECHECK_MIN_SEC` (0.5 s) or more between the decoded segments, and before the first and after the last.
2. **Pre-screen,** with no decode:
   - Silero at `GAP_RECHECK_VAD_THRESHOLD` (0.25) must find at least `GAP_RECHECK_MIN_SPEECH_SEC` (0.3 s) of speech in the gap;
   - the sung-lines sound tagger must give a mean Speech of at least `GAP_RECHECK_MIN_SPEECH_TAG` (0.1), and the gap must not be sung by the sung-lines rule (Singing/Speech below `SUNG_LINES_RATIO`, −0.75). `GAP_RECHECK_MIN_SPEECH_TAG=0` skips the tagger, and so does a tagger that can't load or run: then Silero alone decides, with a warning.
3. **Packed decode:** the gaps that pass, with `GAP_RECHECK_PAD_SEC` (0.25 s) of context each side, are joined by 0.5 s of silence into clips of up to 30 s. Each clip is decoded once as the first pass was (its language, task and prompt) with no VAD, the same on every engine, and each segment goes back to the gap holding its midpoint. On the Whisper engines a short clip alone would still cost a full 30 s encoder pass; the NeMo engines decode in chunks of `NEMO_MAX_CHUNK_SEC` (20 s by default) and gain less from packing.
4. **Accept** per gap, all of:
   - at least 60% of the text's time inside the gap, not in the pad;
   - no loop: compression ratio 2.4 or less;
   - no known hallucination phrase, and not only stock phrases ("Thank you.") with no Silero speech under them, as the speech check rules; a stock phrase someone says is kept;
   - no echo: under half its words in the line before or after, or in the prompt;
   - 0.5 to 6 words per second.

   Neither engine gives these segments a per-segment confidence (`avg_logprob` doesn't reach them on faster-whisper, and OpenVINO GenAI has none per segment), so the tests are the same on both.
5. **Merge:** kept segments, clipped to their gap, join the transcript before the gap filler, the speech check, sung lines and post-processing, which treat them like any other. The clips' own decode reports no live text or progress, so the request's status isn't overwritten.

A file decoded per language (several language runs) is skipped, since its gaps would each need their run's language and task. The log gets counts and each gap's verdict (at DEBUG), never its text. For the threshold sweep, `GAP_RECHECK_DUMP` writes every decoded gap's features, verdict and text to a local file.

**Measured on CPU (2026-12-16): it stays off.** On the five CPU titles (turbo, VAD 0.3, SRT), the loose run checked 582 gaps and decoded 547, keeping 44. The other 503 came back with no text (254), with text only in the context pad (183), as an echo of a neighbouring line (48), at an implausible word rate (17), or as a stock phrase with no speech under it (1). An offline sweep of the Silero and tagger floors over that run found no setting that helps:

| setting | WER | deletions | insertions | spoken lines kept (of 2400) | lines in silence |
| --- | --- | --- | --- | --- | --- |
| off | 0.142 | 0.057 | 0.027 | 2197 | 6 |
| loose (Silero 0.15, no tagger floor) | 0.157 | 0.053 | 0.044 | 2205 | 10 |
| tagger floor 0.2 | 0.145 | 0.054 | 0.031 | 2205 | 6 |

It recovers 8–11 lines but adds more wrong text than it finds. The kept text includes near-duplicates of the first pass's own lines, which the two-neighbour echo test misses; lowercase run-ons from context-free clips; and wrong lines over shouting, where the tagger's Speech is low. A revision would need a flat-text rejection, a wider duplicate check and a tagger floor of 0.2 or more, and even then the yield is small.

### Speech in a language Whisper doesn't know (known limit)

A transcription request that names its language (Bazarr sends `language=en`) decodes every passage as that language, unless `ASR_FORCE_TRANSCRIPTION` (or the request's `force_transcription`) is on. Translation requests, and transcriptions with forced transcription on, follow the language of each passage instead (see `ASR_FORCE_TRANSCRIPTION` in [REFERENCE.md](REFERENCE.md#configuration-reference)), and this paragraph doesn't apply to them. For a language Whisper knows, that mostly works out: Spanish dialogue comes out as an English translation, close to what forced subtitles give, and some lines stay in their own language. For a language it barely knows or an invented one (Arapaho, Scottish Gaelic, a film's alien language), it writes invented words or plausible English that was never said. There is no setting for this. A check was measured on 2026-12-13 and not built: Whisper's language identification can't tell an unknown language from accented or noisy English on short lines (at any model size, it tagged about half of such passages while also tagging up to 1.5% of ordinary English lines), and the one combination that looked safe needs the decoder's word confidence, which OpenVINO GenAI does not report. In ten ordinary English titles (6.85 hours) there was one such passage.

### Cue timing from word times (`SUBTITLE_LAYOUT_WORDS`)

When the server lays out an SRT or VTT request (Bazarr's requests) and has word times, the first cue of a segment starts at its first word, never before the decoder's segment; the last keeps the segment's end, so the text stays up as long as before. The exception is a line that `FASTER-WHISPER` or `INTEL-WHISPER` timed late: it starts where the voice was heard (see [API.md](API.md)). Without words, a cue keeps the decoder segment's start and is cut to `SUBTITLE_MAX_DURATION` (5 s).

The decoder often starts a segment at the end of the sound before the speech: crowd noise, music, a door. Segment timing (`INTEL_SEGMENT_TIMING`) can't move such a start, because the noise is inside a speech region. The cue then shows its text seconds early and is gone when the line is spoken.

- Example: a five-word line in film D, decoder segment 11:01.33–11:08.91, first word at 11:06.14. Without words the cue ran 11:01.33–11:06.33; with words it starts at 11:06.14 (the human cue: 11:06.23).

`SUBTITLE_LAYOUT_WORDS=auto` (the default) asks for words on INTEL-WHISPER with `INTEL_WORD_TIMESTAMPS=true`, and on FASTER-WHISPER (outside hybrid mode).

**Measured** on an Arc A380 (image all-fixes-d2a48c6) by laying out the same decodes with and without words. Four titles (show A, show S, show C, film D); starts against the human cue, mean per title:

| | WER vs human | starts within 0.2 s | starts more than 1 s off | p90 start error | starts 2 s or more before the words |
| --- | --- | --- | --- | --- | --- |
| defaults, no words | 0.255 | 58.4% | 6.8% | 0.685 s | 53 |
| defaults, words | 0.255 | **60.6%** | **3.9%** | **0.469 s** | **31** |
| compact + VAD 0.3, no words | 0.218 | 56.3% | 7.1% | 0.692 s | 40 |
| compact + VAD 0.3, words | 0.218 | **62.2%** | **3.6%** | **0.469 s** | **19** |

- The words and WER are unchanged; only cue times move.
- **Reading speed is kept** (defaults, same four titles):

  | | median cue | cues above 20 characters/s | cues under 1.2 s |
  | --- | --- | --- | --- |
  | no words | 1.92 s | 22.2% | 18.7% |
  | words, last cue ending at its last word (tried first) | 1.79 s | 23.3% | 26.8% |
  | words, last cue keeping the segment end (shipped) | 1.90 s | 21.2% | 20.9% |

  Ending a cue at its last word gave the same start timing but cut how long text stays up, so the end stays the segment's.
- With compact + 0.3 the cues are shorter either way (28% under 1.2 s with words, 22% without): compact itself ends a segment at its last word when it has words.
- **Cost:** the word pass, about 7% more decode time (the same four titles: 1405 s with words, 1315 s without).
- Before this change the layout kept the segment's own start even when it had words, and INTEL word times ran about 0.2 s early (before `INTEL_WORD_LEAD_SEC`). That is why it was off until now.
- **faster-whisper on the CPU (measured 2026-12-16, all-fixes-8949fbe, turbo, VAD 0.3, the five CPU titles, SRT):** with words, the layout splits long segments at word times, and more cues line up with the human ones. An earlier check (the cue times of show A and show S) found the renderings identical; on the current build they aren't (show A: 351 cues → 367).

  | | WER (mean per title) | spoken lines kept (of 2400) | starts within 0.2 s | median start error | loop cues | lines in silence |
  | --- | --- | --- | --- | --- | --- | --- |
  | no words (the old `auto`) | 0.142 | 2197 | 50.0% | 0.205 s | 16 | 6 |
  | words through the layout | 0.141 | 2246 | 51.7% | 0.190 s | 17 | 3 |
  | subgen turbo (reference) | 0.124 | 2268 | 42.5% | 0.247 s | 20 | 73 |

  The gain is the layout's, not the decode's. A separate control, at the 1200 ms pad (so not comparable with the table, which is at the default pad: 2197 without words), asked faster-whisper for words but dropped them before the layout: first-word starts, and no more kept lines (2229 with words, against 2230 without). At the default pad, the +49 (2197 → 2246) comes with the words reaching the layout. **Cost: none measurable.** On a quiet dev01 (cores 4-7, one fresh container per run, nothing else running), one clean pair over the five titles took 893.9 s with words against 931.7 s without (−4.1%), per title between −13.5% and +8.7%, which is run-to-run noise. Two more rounds overlapped other work and aren't counted. The word timestamps come from the same decode: the layout run's SRTs were byte-identical to the earlier runs that asked for words by request.
- **faster-whisper on an NVIDIA GPU:** `auto` asks there too, since the model and the word pass are the same as on the CPU. On an RTX 5080 without words (large-v3, vocal isolation, the same five titles), 119 cues started more than 1 s before the human one and 32 lines were in silence, against 23 and 16 on the Arc A380 with words. A third of those 32 were real lines shown 7 to 55 s early, which word times put right. The cost of the word pass on a GPU isn't measured yet.
- `true` asks every engine. It is not measured on the NeMo engines, and a segment that comes back without words falls back to character-share timing. In `HYBRID_ENGINES` mode `auto` doesn't ask, since the unit, and so the engine, is chosen after the request is read.

### Word lead on FASTER-WHISPER (`FW_WORD_LEAD_SEC`)

faster-whisper times words from the decoder's cross-attention, as INTEL-WHISPER does, and they start early by a steady amount that depends on the model. The engine adds that amount back, to the words and to the segment times it takes from them, so cues timed from words start with the speech. Unset, large-v3 gets 0.15 s and large-v3-turbo 0.08 s. A JSON answer reports it as `word_lead_corrected_sec` ([API.md](API.md)), so a client that corrects word times itself doesn't do it twice. A request without words isn't touched.

Measured on the CPU against Parakeet's word times, the same words matched by text (a negative lead is early):

| model | audio | words | start | end |
| --- | --- | --- | --- | --- |
| large-v3 | show A and show S, every word | 5577 | -0.144 s | -0.162 s |
| large-v3 | the same, first word of each cue | 774 | -0.161 s | |
| large-v3 | five minutes each of show B, show R and show K, every word | 1786 | -0.152 s | -0.172 s |
| large-v3 | a 5-minute clip on an RTX 5080, every word | 364 | -0.152 s | |
| large-v3-turbo | the first 100 segments of five titles, every word | 3144 | -0.068 s | -0.090 s |
| large-v3-turbo | five titles, first word of each cue | 1845 | -0.079 s | |

Adding it moved cue starts onto the human ones, laid out from words with the same decode:

| | cues starting within 0.2 s of the human cue | median start error |
| --- | --- | --- |
| large-v3, show A and show S, no lead | 36.3% | 0.265 s |
| with 0.15 s added | 58.3% | 0.166 s |
| turbo, five titles, no lead | 52.5% | 0.188 s |
| with 0.08 s added | 58.1% | 0.165 s |

### Word Timestamps

Enable `word_timestamps=true` in API calls to get word-level timing information in JSON output. This is useful for precise subtitle alignment and karaoke-style displays.

On `INTEL-WHISPER`, word timings also need `INTEL_WORD_TIMESTAMPS=true` on the server. OpenVINO GenAI computes them from the decoder's cross-attention over the model's alignment heads (the DTW method of OpenAI's reference Whisper), which it can only read from a pipeline built for it, so the setting rebuilds the pipeline at load. That pipeline's decoder runs a decomposed cross-attention for every request, so leave it off unless a client needs words; the DTW pass itself runs only for requests that ask (`word_timestamps=true`), and is skipped for language detection. OpenVINO GenAI reports no per-word probability, so Intel words carry `probability: 1.0`. Words are attached to segments by aligning their letters with the segment text, so a word goes to the segment the decoder put it in; a word whose text is in no segment (a hallucinated repeat) is dropped. The first word after a pause gets the same correction faster-whisper applies, so Intel word timings behave like faster-whisper's. A segment whose words mostly sit more than 2 s outside it is returned without words, as on a plain request: on real film audio those were almost always Whisper hallucinations in silence (a lone "you"), whose words DTW had laid over unrelated speech. Both run the DTW method of OpenAI's reference Whisper, which places words a little early (about 0.2 s against Parakeet on real film audio); a client that needs tighter word timing than that should use `PARAKEET`.

To measure what the setting costs on your own hardware, run `tests/real_audio/test_intel_word_benchmark.py` against the same build twice, once with `INTEL_WORD_TIMESTAMPS=false` and once with `true`, restarting the service in between:

```bash
RUN_REAL_ASR=1 RUN_ASR_BENCHMARK=1 WHISPER_BASE_URL=http://<host>:9000 \
ASR_BENCH_MEDIA=/path/to/movie.mkv ASR_BENCH_LANGUAGE=en ASR_BENCH_SETTING=on \
python3 -m pytest -s tests/real_audio/test_intel_word_benchmark.py
```

`ASR_BENCH_SETTING` (`on` or `off`, required) states how `INTEL_WORD_TIMESTAMPS` is set on the server, since the server does not report it; a run said to be `off` fails if words come back. Each run times a plain request and (when words are available) a word request on the same audio, and writes a report to `reports/intel_words`. The second run also writes `intel-words-compare-<time>.md` with the plain-request slowdown, the extra cost of asking for words, how much the transcript changed, and sanity counts for the words. `ASR_BENCH_MAX_SEC` caps the audio for a shorter run and `ASR_BENCH_REPEATS` takes the median of several requests. `ASR_BENCH_SAVE_RESPONSE=1` also saves each word request's full JSON response next to the report, so word attachment can be replayed offline.

## SSD Protection (RAM-disk)

For high-volume transcription, it is highly recommended to use a `tmpfs` mount to protect your SSD from write wear.

### Configuration

In your `docker-compose.yml`, add:

```yaml
environment:
  - WHISPER_TEMP_DIR=/tmp/whisper
tmpfs:
  - /tmp/whisper:size=2G,mode=1777

```

`mode=1777` is required for restart-safe uploads: `docker compose restart`
remounts tmpfs, so permissions from the image layer are not retained.

### Sizing Guidance

Measured on 2026-12-19 on HolyWhisper 9397019, with film AD (4 h 23 m, the longest film in a 2,325-film library). It was sent Bazarr-style (its audio plus the mapped video path) with vocal isolation on. Each size is the measured peak plus a 25% margin: the logged peak is sampled at most every 5 s and can miss a brief spike.

- **RAM-disk (tmpfs): about 150 MB per audio hour for each job that runs at the same time.** The film's peak was 505.5 MB, its 16 kHz standardized audio, which stays there for the whole job. When the upload isn't served from a mapped path (Bazarr without path mapping, for example), it keeps its own copy there too, which doubles the figure to about 300 MB per audio hour. The shipped `size=2G` is a comfortable default: it holds several long films' audio at once.
- **Docker disk: about 3.2 GB per audio hour for each isolated job that runs at the same time.** It's all in the persistent temp folders: about half is UVR's chunks and their stems, in the job's own folder (`/app/data/tmp/job_<id>`, removed when the job ends), and the rest is the 44.1 kHz input and the merged vocals (there or in `/app/model_cache/temp`). The film peaked at 11.1 GB while UVR merged its stems: the 44.1 kHz stereo input, its chunks, their stems and the merged vocals, each about 635 MB per audio hour. Once transcription starts, about 0.65 GB per audio hour stays, the vocals stem. Without isolation, the disk is used only when the RAM-disk is short.
- A file that doesn't fit the RAM-disk goes to disk on its own (below), so a smaller RAM-disk costs speed, not results. UVR's merged stem goes to disk when the RAM-disk lacks room for it.
- **Dynamic Fallback**: Each temp file goes to the RAM-disk while it keeps `WHISPER_TEMP_MIN_FREE_MB` (default `256` MB) free, or 1.5× the file's estimated size when that is more (uploads, standardized audio and audio slices give one). Otherwise it goes to persistent storage: the job's own folder (`/app/data/tmp/job_<id>`) once the job is running, logged once per job as "The temp folder is short of space for this job", or `PERSISTENT_TEMP_DIR` for an upload saved before the job starts. If standardization still runs out of space on the RAM-disk, it converts once more on disk and logs "disk fallback".

## Intel segment timing

`INTEL-WHISPER` silences the audio outside VAD speech before decoding (padded by `VAD_SPEECH_PAD_MS`, default 500 ms), and Whisper puts many segment starts inside that silence. On a full film (film D, scored against a Parakeet run and the human subtitle), 187 of 426 starts after a pause were more than 0.3 s early, some by many seconds. `INTEL_SEGMENT_TIMING=true` (the default) corrects the times after decoding:

- **Starts in silence.** A segment start where the detector heard no speech (the silenced audio, or the pad either side of speech) moves to the detector's own unpadded speech start less 300 ms. Silero reports a start about 0.25 to 0.3 s after speech audibly begins. Measured live on an Arc A380, the median start error after a pause on that film went from -0.26 s to -0.04 s, and the share within 0.2 s from 43% to 70%. The 300 ms lead was chosen by replaying leads of 0 to 400 ms offline; that replay used a separate VAD pass whose speech edges differ slightly from the server's, and gave 58% for the same lead. A move that would leave a segment shorter than 0.1 s is not made, so a hallucinated line lying wholly in silence keeps its times. On a word request a start goes no further than 0.05 s before its first word ends, and a first word that began earlier is cut to the new start. Stopping where the word begins was replayed on the same film: 62 more starts came more than 0.3 s early, and only two fewer were that late.
- **Whole-second grid segments (word requests).** Decoding greedily, Whisper large-v3 often falls into a rhythm of whole-second timestamps: runs of segments a whole number of seconds long (at least 1 s, within 5 ms) that drift up to 2 s from the speech while the words stay right. This is the decoder's own timestamp tokens, not an OpenVINO GenAI cut, and it happens with VAD on or off and with any repetition penalty. When the segments carry word timings, such a segment takes its start from its first word (never before the previous segment ends) and its end from its last word (never shorter, never past the next segment's start). A request without word timings has nothing inside such a run to correct from, so only its starts in silence are corrected. On `INTEL-WHISPER` segments carry word timings when the server has `INTEL_WORD_TIMESTAMPS=true` and the request asks for `word_timestamps=true`.
- **Ends are left alone.** They run early rather than late (about -0.3 s before a pause), so moving them by the same rule made them worse.

The model hears exactly the same audio either way: VAD runs once unpadded and the engine applies the pad with Silero's own rule, which gives identical regions. Transcripts are therefore unchanged; only times move. Fading the mask edges, attenuating instead of zeroing, and a 200 ms pad were each measured and rejected: each changed 17 to 24% of the transcript, and lost speech or added hallucinations, for a smaller timing gain. Set `INTEL_SEGMENT_TIMING=false` to get the decoder's raw times.

## Intel window padding (`INTEL_WINDOW_PAD_SEC`)

OpenVINO GenAI crashed (SIGSEGV) in the word-timestamp pass when a chunk ended a few samples past a 30 s window boundary (openvinotoolkit/openvino.genai#5262), so every INTEL chunk that doesn't end on a 30 s multiple gets `INTEL_WINDOW_PAD_SEC` (default 1 s, 0–30) of zeros, never past the next multiple, and whatever starts in the padding is dropped again. `30` pads to the next multiple, the earlier behaviour; `0` turns padding off.

The pad doesn't cover every case. GenAI starts each window after the first where the previous one's last timestamp ended, so a window one mel frame long can still come up inside a chunk. On the Arc A380 with large-v3-turbo (2026-12-16), show D crashed in chunk 3 of 8, 13 minutes in, on both tries, and the request returned HTTP 500. The isolated engine retries a crash before the first segment without word timestamps. A crash after segments were returned is now resumed too (`resumable_decode`): the segments in hand are kept, and the rest is decoded from the last kept end with word timestamps off for the next 360 s by default (`INTEL_ASR_CHUNK_DURATION` plus the 60 s a split point can move to find a silent gap: the longest a chunk can be, so the crashed chunk is covered even when its segments all arrived at once) and from there to the next pause in the speech, looked for up to 60 s further, then on again. The cues in that stretch get phrase timings; the rest of the file keeps its words. A resume costs one worker reload (the model loads again; not timed on its own yet) on top of the remaining decode. A timeout, an error the worker reported, or a crash with words already off still fails the request. openvino.genai#5262 proposes the upstream remedy, an empty-path guard in `match_words_to_alignment_path`; no fix has shipped yet.

**Padding to the next boundary costs a window.** GenAI starts each window where the last segment ended, not on 30 s steps. So with the padding running to the next boundary, the window that reaches the real end usually leaves most of the padding for one more window, where Whisper writes "Thank you." over the zeros.

Measured on dev01's CPU (all-fixes code, `vad_filter` and word timestamps on, greedy), on six plugin-style windows (90 s or 120 s plus 171 samples, from show C, show B and show D):

| padding | windows decoded past the real end | generated tokens, per clip |
| --- | --- | --- |
| to the next 30 s boundary (`30`) | 6 of 6 clips ("Thank you." in the padding) | +41 to +76 against no padding on five clips (one: −5) |
| 1 s (`1.0`, the default here) | 0 of 6 | within ±10 of no padding |
| none (`0`) | 0 of 6 | — |

- Timing isn't quoted from the CPU run: the machine wasn't quiet. None of these clips crashed on the CPU. On 2026-12-23 one other clip did (show B, 0:19:50 to 0:22:40, large-v3-turbo with word timestamps), each time it was tried.

**Measured on the Arc A380** (one image, `INTEL_WINDOW_PAD_SEC` 0, 1 and 30; word timestamps on; nothing else on the card):

| clip | `0`: no padding | `1` (the default) |
| --- | --- | --- |
| a 120 s + 171-sample plugin window that crashed in production | worker SIGSEGV, answered without words | no crash |
| near-silent audio, 120 s + 171 samples | worker SIGSEGV, answered without words | no crash, word times returned |
| near-silent audio, 120 s + 800 or + 8000 samples | no crash | no crash |

On 20 plugin-style windows (120 s + 171 samples from three titles, `vad_filter` on):

| | `1` | `30` (whole windows, the previous behaviour) |
| --- | --- | --- |
| server time, 20 calls | 318.9 s | 331.3 s (+3.9%) |
| text identical | 12 of 20 windows | |
| WER against the human subtitles, the 8 windows that differ | 0.172 (last 30 s: 0.285) | 0.172 (last 30 s: 0.285) |

- Every difference is in a window's last 30 s, where the two settings decode a different last window.
- The differences go both ways: 1 s is better on 3 windows, worse on 2 and the same on 3.

## Checking a subtitle's readability (`scripts/subtitle_checks.py`)

WER ignores case and punctuation, so it can't see several faults a viewer notices at once. The script reads one SRT the service wrote and lists them:

```bash
python3 scripts/subtitle_checks.py run.srt --reference human.srt --baseline other_run.srt --prompt "the hotwords or initial prompt"
```

- **Lowercase streams:** 3 or more cues in a row, each of three or more words with letters, no capital and no sentence punctuation. That's a decode window that started mid-sentence and ran on.
- **Run-ons:** a cue covering 3 or more reference cues, or 2 more than 2 s apart, where speakers or lines ran together. Needs `--reference`.
- **Dropouts:** 30 s windows where the reference and `--baseline` each have 4 or more cues, and the run has at most a quarter of what `--baseline` has there. Needs `--reference` and `--baseline`.
- **Notes on spoken lines:** ♪ cues where every overlapping reference cue has none. Needs a reference that marks its songs.
- **Prompt echoes:** three whole words in a row of `--prompt` repeated where no reference cue within 3 s has them. Without `--reference` every repeat is flagged, real speech included, so pass one to excuse lines that were really said.

`--json` prints the flagged cues for scripting. The report is for reading, not a pass/fail gate.
