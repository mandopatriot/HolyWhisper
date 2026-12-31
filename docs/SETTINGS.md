# Settings reference

Every environment variable the service reads, one row each. A setting already described elsewhere links to that description instead of repeating it. The settings described nowhere else are described here, so this is their only copy. The entrypoint's own settings (`PUID`, `PGID`, `HOLYWHISPER_EXTRA_GIDS`) are in [REFERENCE.md](REFERENCE.md#configuration-reference).

Write switches as `true` or `false`. An empty value turns most of them off, even one that is on by default, so leave out a switch you don't want to change. A number setting that is empty, isn't a number, or is outside the range given for it falls back to its default, usually with a warning in the log unless it's empty.

`tests/unit/test_settings_reference.py` keeps the list complete for the service code (`modules/` and `holywhisper.py`; tooling under `scripts/` isn't a service setting). It reads the code with `ast`. It counts direct reads (`os.environ`, `os.getenv`), and reads through helper functions that pass a parameter on to a read, to any depth, including names built with f-strings. It also counts names taken from a literal list or dict, including one imported from another module. It fails when a variable read has no row here, when a row names a variable the code no longer reads, when a variable has two rows, or when a read's name can't be worked out at all. Variables the service only sets for its own processes are writes, not reads, and aren't listed.

## Engine, devices and performance

| Variable | Default | Description |
| --- | --- | --- |
| `AGGRESSIVE_OFFLOAD` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_BEAM_SIZE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_COMPUTE_TYPE` | `AUTO` | Compute precision for the engine, passed as given in lower case (for example `float16`, `int8_float16`, `int8`). `AUTO` picks `int8` on the CPU. On an NVIDIA card it picks `float16`, or the best type CTranslate2 has for an older card without it. The startup banner shows the choice. On the CPU, half-precision types run as `int8`. `INTEL-WHISPER` doesn't use it, and with `PARAKEET` only the Whisper companion does. |
| `ASR_DEVICE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_ENGINE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_ISOLATE_ENGINES` | on | Run each ASR engine in its own worker process. `0`, `false`, `no` or `off` runs engines inside the API process. |
| `ASR_ISOLATE_PREPROCESSING` | same as `ASR_ISOLATE_ENGINES` | Run vocal separation in its own worker process. It's a separate switch because UVR is where ONNX Runtime's CUDA provider holds device memory an in-process purge can't free, and where contexts from different vendors collide. A film too long for the RAM folder gets a separator of its own, and only the worker process takes that one off the card as soon as its job ends. |
| `ASR_MODEL` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_MULTILINGUAL_SEGMENTATION` | `true` | When the quick language vote suspects more than one language, scan the file per 30 s chunk and transcribe each language run on its own, instead of forcing one language across the file. A file with one language doesn't pay for that scan, but a request without `language` still takes longer, see [`/asr`](API.md#post-asr). |
| `ASR_PREPROCESS_DEVICE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_PREPROCESS_THREADS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_THREADS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `CPU_CORE_LIMIT` | `4` | CPU cores to plan for. ASR and preprocessing threads are each capped at this. A `MAX_CPU_UNITS` above 1 divides it, so each job gets fewer threads. If preprocessing and FFmpeg threads together exceed it by more than 2, the log has a warning. |
| `CENTER_CHANNEL` | `true` | Decode a surround track from its centre channel; `false` always downmixes. Described in [TUNING.md, Centre channel on surround audio](TUNING.md#centre-channel-on-surround-audio-center_channel). |
| `DEBUG` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ENABLE_LD_PREPROCESSING` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ENABLE_LD_REQUEST_COALESCING` | `true` | Concurrent identical `/detect-language` requests for the same local file share one run instead of each running. |
| `ENABLE_VOCAL_SEPARATION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `FFMPEG_FILTER` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `FFMPEG_HWACCEL` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `FFMPEG_THREADS` | `1` | Threads each ffmpeg audio decode may use (request audio, the VAD's decode and language-detection clips). |
| `FLAT_REDECODE_KEEP_WORDS` | unset or empty: on for FASTER-WHISPER, and for INTEL-WHISPER on the processor, off for INTEL-WHISPER on a card | Lowercase lines whose second decode isn't good enough keep their words and still get its capitals and punctuation, and so do long English runs, which are decoded again in pieces for it (FASTER-WHISPER). `true` or `false` counts for every unit. Described in [TUNING.md, Lowercase streams (`INTEL_FLAT_REDECODE`)](TUNING.md#lowercase-streams-intel_flat_redecode). |
| `FW_EARLY_STOP_SEARCH` | unset or empty: on for large-v3-turbo on the processor, off on a card and for other models | On FASTER-WHISPER, search a 30-second window again when its text stops 8 s or more before its sound does, and add the lines behind that stop when the longer text scores better and the model was sure of the added words, 0.70 or more on average. This second search always uses five candidates, also with `ASR_BEAM_SIZE=1`. A scene can go missing without it. The lines that are there stay as they are, only the last one before the added lines ends earlier when it would reach into them, or takes other times when its last word was found too late. Only for requests with word times, which `SUBTITLE_LAYOUT_WORDS` asks for by itself for SRT and VTT, but not when the request sets `max_line_width` or `word_timestamps=false`. Plain text and JSON without word times don't get the lines. An added line in lowercase stays lowercase. `true` or `false` counts for every unit and model. INTEL-WHISPER never does it. Described in [TUNING.md, Windows that end early (`FW_EARLY_STOP_SEARCH`)](TUNING.md#windows-that-end-early-fw_early_stop_search). |
| `FW_FLAT_REDECODE` | `true` | On FASTER-WHISPER, decode a lowercase stream again as its own clip; `false` turns it off. Described in [TUNING.md, Lowercase streams on FASTER-WHISPER](TUNING.md#lowercase-streams-on-faster-whisper-fw_flat_redecode). |
| `FW_WORD_LEAD_SEC` | unset: `0.15` for large-v3, `0.08` for large-v3-turbo | Seconds added to every FASTER-WHISPER word time, never past the end of the audio. `0` turns it off; values outside 0–0.5 fall back to `0.15`. Set, one value applies to every model. Described in [TUNING.md, Word lead on FASTER-WHISPER](TUNING.md#word-lead-on-faster-whisper-fw_word_lead_sec). |
| `HALLUCINATION_REPETITION_THRESHOLD` | — | Described in [ARCHITECTURE.md, Transcription Flow (/asr)](ARCHITECTURE.md#transcription-flow-asr). |
| `HALLUCINATION_SILENCE_THRESHOLD` | unset | Removed in 2.2, because it never dropped a line. Setting it only logs a warning. |
| `HOST` | `0.0.0.0` | Address the HTTP server listens on. The image's health check asks `127.0.0.1`, so with any other single address the container shows as unhealthy. |
| `HYBRID_ENGINES` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INITIAL_PROMPT` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_ASR_CHUNK_DURATION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `LD_MIN_CONFIDENCE` | `0.5` | A language-detection vote counts only at this confidence (0–1) or above. The same bar applies when a run of another language is split out. |
| `LD_VAD_THRESHOLD` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `LOG_RETENTION_DAYS` | `7` | Days of rotated log files kept. Also shown and changeable on the dashboard (`/system/settings`, 1–90). A change there lasts until the container restarts. |
| `MAX_AMD_UNITS` | unset | Removed in 2.2, because the server doesn't use AMD cards. Setting it only logs a warning. |
| `MAX_CPU_UNITS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `MAX_AUDIO_HOURS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `MAX_CUDA_UNITS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `MAX_GPU_UNITS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `MAX_NPU_UNITS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `MAX_UPLOAD_GB` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `MODEL_IDLE_TIMEOUT` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `OPEN_PORT_FIRST` | `false` | Open port 9000 as the first step of a start, before the libraries load. A client that asks meanwhile waits for its answer. With `false` it is refused, and Bazarr drops a film after three tries in 12 seconds, until its next search. On a slow machine, or after an update, a start can take longer than that. With `true` Bazarr gets through a start of up to about 20 seconds, because it stops an upload that makes no progress for 5 seconds. |
| `SHORT_REQUESTS_FIRST` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SHORT_REQUEST_MAX_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SMART_SAMPLING_SEARCH` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_PROMO_DURATION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_PROMO_ENABLED` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_PROMO_TEXT` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `TELEMETRY_RETENTION_HOURS` | `24` | Hours of dashboard telemetry kept in memory. A restart clears it. Also shown and changeable on the dashboard (`/system/settings`, 1–720). A change there lasts until the container restarts. |
| `UVR_CHUNK_DURATION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `VAD_MIN_SILENCE_DURATION_MS` | `500` | Silence the speech VAD needs before it ends a speech region, for every engine and the gap filler. |
| `VAD_SPEECH_PAD_MS` | `500`; unset, faster-whisper's decode keeps its own `400` | Speech padding around VAD regions, a whole number of ms (0 or more). Unset or blank means the defaults below; any other value is ignored with a warning. Its `500` default pads INTEL-WHISPER's mask (see [TUNING.md, Intel segment timing](TUNING.md#intel-segment-timing)) and, on every engine, the VAD scans of the gap filler and the resume path, and NeMo's chunking. faster-whisper's own decode VAD gets it only when it's set; unset, it keeps faster-whisper's 400 ms. See [TUNING.md, VAD Filter](TUNING.md#vad-filter). |
| `VAD_THRESHOLD` | `0.5`; `0.3` for FASTER-WHISPER under the CPU turbo default | Speech probability (0–1) at which the speech VAD marks audio as speech for transcription. Unset, FASTER-WHISPER running the CPU turbo default (see [TUNING.md, large-v3-turbo on the CPU](TUNING.md#large-v3-turbo-on-the-cpu)) uses 0.3 and INTEL-WHISPER uses `INTEL_VAD_THRESHOLD`'s 0.3. A value set here applies to FASTER-WHISPER, and to INTEL-WHISPER only while `INTEL_VAD_THRESHOLD` is unset. Language detection uses its own, looser `LD_VAD_THRESHOLD`. |
| `VERIFY_RUNTIME` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `VOCAL_SEPARATION_MODEL` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `WHISPER_BUILD` | set by the image | The git commit the image was built from, stamped at build time from the `WHISPER_BUILD` build arg (the fork's image workflow passes it); not a setting to change. Shown as `build` in `/` and `/status`, so an HTTP check can confirm which build a server runs; empty when the image was built without it. |
| `HOLYWHISPER_SOURCE_URL` | `https://github.com/mandopatriot/HolyWhisper` | Where the service's source is. It must be a plain http or https URL with a host, and no credentials, query, fragment, spaces or control characters. Anything else falls back to the default with a warning, so check the log after changing it. The dashboard footer links to it and `/` and `/status` return it as `source`, with `licence`, as AGPL-3.0 section 13 asks of a network service. When `WHISPER_BUILD` is a commit sha the link points at that commit (`<url>/tree/<sha>`). A fork that changes the code sets this to its own source. |
| `WHISPER_IMAGE_EDITION` | set by each published image | The image's edition (its build target, such as `intel`). Shown next to the version on the dashboard and in `/status`; empty when running outside a published image. |

## INTEL-WHISPER

| Variable | Default | Description |
| --- | --- | --- |
| `INTEL_BEAM_NO_REPEAT_NGRAM_SIZE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_COMPACT_GAP_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_LOOP_REDECODE` | — | Described in [TUNING.md, Decoder loops (`INTEL_LOOP_REDECODE`)](TUNING.md#decoder-loops-intel_loop_redecode). |
| `INTEL_HOLE_REDECODE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_FLAT_REDECODE` | — | Described in [TUNING.md, Lowercase streams (`INTEL_FLAT_REDECODE`)](TUNING.md#lowercase-streams-intel_flat_redecode). |
| `INTEL_GPU_BEAM_SEARCH` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_KEEP_DRIFTED_GRID_WORDS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_MAX_NEW_TOKENS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_MAX_NEW_TOKENS_EN` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_REPETITION_PENALTY` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_SEGMENT_TIMING` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_VAD_THRESHOLD` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_TOKEN_GUARD` | `off` | `off`, `speed` or `bounded`: the in-request GPU memory guard for English word-timestamp requests. See [TUNING.md, In-request memory guard](TUNING.md#in-request-memory-guard-intel_token_guard). |
| `INTEL_TOKEN_GUARD_LOOP_MB` | `1600` | MiB a looping window at 448 tokens adds (0–65536); in `bounded` mode, 448 only while the card has this free. See [TUNING.md](TUNING.md#in-request-memory-guard-intel_token_guard). |
| `INTEL_TOKEN_GUARD_SAFE_CAP` | `224` | The tokens per window (1–448) `bounded` mode falls back to when the card lacks that room. See [TUNING.md](TUNING.md#in-request-memory-guard-intel_token_guard). |
| `INTEL_VAD_MODE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_WINDOW_PAD_SEC` | — | Described in [TUNING.md, Intel window padding (`INTEL_WINDOW_PAD_SEC`)](TUNING.md#intel-window-padding-intel_window_pad_sec). |
| `INTEL_WORD_LEAD_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_WORD_TIMESTAMPS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_WORKER_GPU_MEM_HEADROOM_MB` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_WORKER_GPU_MEM_LIMIT_MB` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `INTEL_WORKER_RECYCLE_REQUESTS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |

## NeMo engines

| Variable | Default | Description |
| --- | --- | --- |
| `NEMO_BATCH_SIZE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `NEMO_COMPANION_DEVICE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `NEMO_GPU_MEM_LIMIT_MB` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `NEMO_MAX_CHUNK_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `NEMO_MODEL` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `NEMO_QUANTIZATION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |

## Language detection and segments

| Variable | Default | Description |
| --- | --- | --- |
| `ASR_FORCE_TRANSCRIPTION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_SEGMENT_FIRST` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `ASR_SEGMENT_LANGUAGES` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SEGMENT_CLIP_MERGE_GAP_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SEGMENT_FIRST_MIN_REGIONS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SEGMENT_RUN_MIN_SWITCH_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SEGMENT_RUN_MIN_SWITCH_SHARE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SEGMENT_SPLIT_MIN_SILENCE_MS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SEGMENT_SPLIT_PAD_MS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |

## Voice activity detection

| Variable | Default | Description |
| --- | --- | --- |
| `VAD_FFMPEG_TIMEOUT_SEC` | `1800` | Deadline for the ffmpeg decode that feeds the VAD. An empty value means the default; `0` turns the deadline off. |

## Filtering

| Variable | Default | Description |
| --- | --- | --- |
| `GAP_RECHECK` | `false` | Decode speech again where the first pass wrote nothing, with its own guards against invented text. Off while it is measured. See [TUNING.md, Gap re-check](TUNING.md#gap-re-check-gap_recheck). |
| `GAP_RECHECK_DUMP` | empty | Measurement only: a local JSON-lines file that gets each decoded gap's features, verdict and text, for the offline threshold sweep. Empty writes nothing. |
| `GAP_RECHECK_MIN_SEC` | `0.5` | The shortest gap (0.1–30 s) that is checked: between segments, before the first or after the last. See [TUNING.md](TUNING.md#gap-re-check-gap_recheck). |
| `GAP_RECHECK_MIN_SPEECH_SEC` | `0.3` | Seconds of Silero speech (0–30) a gap needs before it is decoded. See [TUNING.md](TUNING.md#gap-re-check-gap_recheck). |
| `GAP_RECHECK_MIN_SPEECH_TAG` | `0.1` | The sound tagger's mean Speech probability (0–1) a gap needs; `0` skips the tagger and its sung check. If the tagger can't load or run, Silero alone decides (logged). See [TUNING.md](TUNING.md#gap-re-check-gap_recheck). |
| `GAP_RECHECK_PAD_SEC` | `0.25` | Seconds of context (0–2) decoded on each side of a gap. See [TUNING.md](TUNING.md#gap-re-check-gap_recheck). |
| `GAP_RECHECK_VAD_THRESHOLD` | `0.25` | Silero's speech threshold (0.05–0.95) for the gap pre-screen. See [TUNING.md](TUNING.md#gap-re-check-gap_recheck). |
| `HALLUCINATION_COMPRESSION_RATIO` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SPEECH_CHECK` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SPEECH_CHECK_PAD_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |

## Subtitles

| Variable | Default | Description |
| --- | --- | --- |
| `SUBTITLE_DEFAULT_LAYOUT` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_HIGHLIGHT_WORDS` | `false` | Default for the `subtitle_highlight_words` request parameter (cues that highlight word by word). A request's own value wins. While it's on, the server's default line layout isn't applied. |
| `SUBTITLE_LAYOUT_WORDS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_MAX_CPS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_MAX_DURATION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_MAX_LINES` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_MAX_LINE_WIDTH` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_MIN_DURATION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_MIN_GAP` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_READABILITY` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUBTITLE_REPAIR_EARLY_STARTS` | `true` | `FASTER-WHISPER` sometimes leaves the first word of a line before a long pause, so the word stands alone long before the rest, or the whole line comes too early. This puts the word back to the rest of its line, where the server lays the subtitle out from word timings. Only a word with a capital letter moves, over a pause of at least 2 s and with no mark after it (a title such as Mr. may have its full stop), and only if the speech detector heard nobody say it there. JSON answers don't change. |
| `SUBTITLE_REPAIR_LATE_STARTS` | `true` | Some lines are timed late by the engine. This starts them where the speech detector heard the voice, at most 1.5 s earlier, and up to 3 s earlier on `INTEL-WHISPER` for a first word said alone before a pause. It covers both `FASTER-WHISPER` and `INTEL-WHISPER`, where the server lays the subtitle out from word timings. JSON answers don't change. |
| `SUBTITLE_REPAIR_SHORT_FORMS` | `true` | Whisper sometimes bends a short form ("don' t", "don t", "isn'nt", "don´t") or writes "I" with a small letter. This mends those few spellings in English lines, where the server lays the subtitle out. No other word is touched. JSON answers don't change. |
| `TRANSLATE_WITH_LARGE_V3` | `true` | A translate request on a unit running large-v3-turbo, which can't translate, runs on large-v3 instead: the unit's engine is swapped for the request and back afterwards, and large-v3's weights are fetched once, pinned. `false` refuses such requests with HTTP 400. |

## Sung lines

| Variable | Default | Description |
| --- | --- | --- |
| `SUNG_LINES` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_DROP_BACKGROUND` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_KEEP_SPEECH` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_MARKS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_MARK_SHORT_RATIO` | — | Described in [TUNING.md, Short sung runs (`SUNG_LINES_MARK_SHORT_RUN_SEC`, `SUNG_LINES_MARK_SHORT_RATIO`)](TUNING.md#short-sung-runs-sung_lines_mark_short_run_sec-sung_lines_mark_short_ratio). |
| `SUNG_LINES_MARK_SHORT_RUN_SEC` | — | Described in [TUNING.md, Short sung runs (`SUNG_LINES_MARK_SHORT_RUN_SEC`, `SUNG_LINES_MARK_SHORT_RATIO`)](TUNING.md#short-sung-runs-sung_lines_mark_short_run_sec-sung_lines_mark_short_ratio). |
| `SUNG_LINES_MATCH` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_MIN_AUDIO_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_MIN_RUN_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_RATIO` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_RECOVER` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_RECOVER_SPEECH` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_TAGGER_DURING_ISOLATION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `SUNG_LINES_TAGGER_STEP_SEC` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |

## Vocal separation (UVR)

| Variable | Default | Description |
| --- | --- | --- |
| `SELECTIVE_ISOLATION_MUSIC` | `0` (off) | Isolate only the stretches where the sound tagger hears music at or above this probability (0–1), and decode the rest from the mix. A request's `selective_isolation` overrides it. Described in [TUNING.md, Selective isolation](TUNING.md#selective-isolation-selective_isolation_music). |
| `UVR_FULL_BAND` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `UVR_KEEP_PIECES` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `UVR_MDX_BATCH_SIZE` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `UVR_MDX_OVERLAP` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `UVR_OPENVINO_OPTIONS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `UVR_OPENVINO_PRECISION` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `UVR_PREPARE_AHEAD` | `false` | Faster vocal isolation on a graphics card, worth trying on a slower one: on an Arc A380 a film took 3 to 9% less time and an episode 5 to 15%, on an RTX 5080 it made no real difference. The voice is the same. It takes up to 254 MB more memory and gives the processor more work. Described in [TUNING.md, Faster vocal isolation](TUNING.md#faster-vocal-isolation-uvr_prepare_ahead). |
| `UVR_WORKER_CALL_TIMEOUT_SEC` | `1800` | Deadline for one call into the vocal-separation worker, and how long a separation may go without getting further. A slow one that gets on may take longer. On expiry the worker restarts, so a wedged separation doesn't hold the device for every later request. `0` turns the deadline off. |

## Worker processes

| Variable | Default | Description |
| --- | --- | --- |
| `ASR_WORKER_CALL_TIMEOUT_SEC` | `1800` | Deadline for one call into an engine worker. On expiry the worker is shut down and the next call starts a new one, so a hung decode costs one request, not the service. `0` turns the deadline off. |

## Startup and hardware detection

| Variable | Default | Description |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | *(unset)* | Standard CUDA setting. The service sets it to empty in its GPU and NPU worker processes, both engine and vocal-separation workers. In a separation worker an empty value means CUDA can't start, so an OpenVINO session runs without a CUDA context beside it. |
| `DEVICE` | `auto` | Older name for `ASR_DEVICE`, read only at startup to choose library paths, and only when `ASR_DEVICE` is unset or empty. |
| `HIP_VISIBLE_DEVICES` | unset | Removed in 2.2, because the server doesn't use AMD cards. Setting it only logs a warning. |
| `INTEL_DEEP_OV_PROBE` | `false` | At startup, also ask OpenVINO for each GPU/NPU's full device name and log it. Off by default because the probe opens each device. |
| `INTEL_OPENVINO_DIR` | `/opt/intel/openvino` (set by the images) | Where the OpenVINO runtime lives. The images set it, together with `LD_LIBRARY_PATH`; see the OpenVINO runtime env note in [SETUP.md](SETUP.md#runtime-notes). |
| `LD_LIBRARY_PATH` | set by the images | Library search path; the Intel images extend it with OpenVINO's runtime libraries. See `INTEL_OPENVINO_DIR`. |
| `LIBVA_DRIVER_NAME` | `iHD` (set by the images) | Logged at startup with the other Intel runtime variables, for support. The service doesn't otherwise read it. |
| `OCL_ICD_VENDORS` | *(unset)* | Logged at startup with the other Intel runtime variables, for support. The service doesn't otherwise read it. |
| `ROCM_PATH` | unset | Removed in 2.2, because the server doesn't use AMD cards. Setting it only logs a warning. |
| `WHISPER_WORKER_CONTEXT` | *(unset)* | Set by the service itself on the processes it starts for engines and separation. `1` makes a process skip hardware probing, because the parent assigns its unit. Not a user setting. |
| `ZE_AFFINITY_MASK` | *(unset)* | Logged at startup with the other Intel runtime variables, for support. The service doesn't otherwise read it. |

## API access and security

| Variable | Default | Description |
| --- | --- | --- |
| `ADMIN_API_KEY` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `API_KEY` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `CORS_ALLOWED_ORIGINS` | *(empty)* | Older name for `CORS_ORIGINS`, read only when `CORS_ORIGINS` is unset. |
| `CORS_ALLOW_ALL` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `CORS_ORIGINS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `METRICS_ENABLED` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `TRUSTED_HOSTS` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `WHISPER_API_KEY` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |

## Paths and state

| Variable | Default | Description |
| --- | --- | --- |
| `HF_HOME` | `/app/model_cache/huggingface` | Folder of the Hugging Face library, set by the images. Downloaded models and a saved login are in it. |
| `HF_TOKEN` | — | A Hugging Face access token for the model downloads. The built-in models don't need one. When it's set, a saved login isn't read. |
| `HF_TOKEN_PATH` | `token` in `HF_HOME` | The file with a saved Hugging Face login. If the service may not read it, it says so in the log and downloads without a login. |
| `OV_CACHE_DIR` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `WHISPER_APPROVED_ROOTS` | — | Described in [API.md, `POST /asr`](API.md#post-asr). |
| `WHISPER_AUTO_APPROVE_MOUNTS` | — | Described in [API.md, `POST /asr`](API.md#post-asr). |
| `WHISPER_LOG_DIR` | the state directory | Where log files are written. Falls back to the state directory, then a runtime directory, if it isn't writable. |
| `WHISPER_PERSISTENT_DIR` | `/app/data` | Directory for state that must survive container recreation (task history, analytics). Falls back to `.state` under the OpenVINO cache directory if it isn't writable. |
| `WHISPER_STATE_DIR` | the persistent directory | Directory for runtime state, such as the task history and analytics. The first writable candidate wins. |
| `WHISPER_TEMP_DIR` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `WHISPER_TEMP_MIN_FREE_MB` | — | Described in [REFERENCE.md, Configuration Reference](REFERENCE.md#configuration-reference). |
| `XDG_CACHE_HOME` | — | Folder for the caches of the libraries, set by `docker-compose.yml`. The Hugging Face folder is in it when `HF_HOME` isn't set. |

## History

| Variable | Default | Description |
| --- | --- | --- |
| `WHISPER_LEGACY_STATE_DIR` | — | Described in [SETUP.md, Method 2: Local Build](SETUP.md#method-2-local-build). |
