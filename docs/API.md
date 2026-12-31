# API Reference

## Endpoints

## Endpoint Treatment Policy

Request handling is normalized into two execution classes:

- **Standard ASR class**: `/asr`, `/v1/audio/transcriptions`, `/v1/audio/translations`
  - Same scheduler priority (standard)
  - Same preprocessing/inference pipeline
  - `/v1/audio/translations` forces `task=translate`
- **Priority Language-ID class**: `/detect-language`, `/detectlang`
  - Same scheduler priority (high)
  - Same language-detection pipeline

Operationally, `/v1/audio/...` is treated as an OpenAI-compatible surface over the same ASR core behavior used by `/asr`.

### `GET /`

Health check and dashboard entry point. Returns JSON with service identity when called programmatically, or renders the HTML monitoring dashboard when accessed via browser (`Accept: text/html`).

### `GET /health`

For health checks, such as Docker's. Answers `200` with `{"status": "ok"}` while the server takes jobs, also while it still downloads models at startup. Answers `503` with `{"status": "models_unavailable"}` when a speech model couldn't be downloaded, until a transcription works. A missing model for vocal isolation or the sound tagger is only in the log, because jobs go on without it. Needs no key, starts no model work and isn't logged. The images and `docker-compose.yml` use it.

### `GET /status`

Returns hardware pool status, active sessions, telemetry history, and version.

Three version-ish fields travel together: `version` is the bare release number (`"1.4.0"`),
`edition` names the image variant (`"nvidia-intel"`, `"full"`, ...), and `version_display`
combines the two (`"1.4.0 nvidia-intel"`). **Prefer `version_display` when showing a version
to a person** -- two hosts on the same release can be running different images, and only that
field distinguishes them.

`build` is the git commit the image was built from, when the image was built with the
`WHISPER_BUILD` build arg (the fork's image workflow sets it), else `""`. It's also in the JSON
answer of `GET /`. Use it to confirm which build a server runs.

`features` lists what a client may use beyond the basic requests. So far that is `path_window`,
[a part of a film](#a-part-of-a-film) without an upload, for a transcription and for `/detect-language`.

Each entry in `hardware_units` carries `asr_execution` and `uvr_execution`, describing where
that stage actually runs on that unit — `device`, `accelerated`, `fallback` (an accelerator
unit whose work landed on the CPU), and `measured` (read from a loaded engine, rather than
resolved from configuration). A unit in the pool is where a task is *dispatched*; these say
where it executed, which differs whenever the engine has no backend for that silicon.

`asr_engine` names the engine and `supported_asr_engines` lists every accepted value,
including `PARAKEET`. When the NeMo engine runs, `engines.nemo` says which model:
`model` (e.g. `nemo-parakeet-tdt-0.6b-v3`), its pinned `revision`, `quantization`,
`companion_device`, and the `languages` it transcribes itself -- everything else goes to its
Whisper companion. The engine name alone does not identify the model, so benchmark reports
record this block.

**Ordering Guarantee**: Returned task lists are sorted by task start/arrival time (`start_time`, then `task_id`) so dashboard and API consumers observe a stable FIFO chronology.

**What `/status` shows of a task**: `task_id`, `type`, `status`, `stage`, `progress`, `unit_id`,
`unit_name`, `video_duration`, `current_position`, `start_time`, `start_active`,
`start_inference`, `is_priority`, `isolation_skipped` (only when [vocal isolation](#post-asr) was
skipped) and `filename`, the upload's base name only. A task's transcript and live text, logs,
caller details, request body and paths aren't in `/status`; they're in `GET /history` and
`GET /system/tasks/{task_id}`, behind the admin check. `/status` has no `history` list either.

### `GET /metrics`

Counters for [Prometheus](https://prometheus.io) in its text format. Off by default and 404 until `METRICS_ENABLED=true`. It asks for `API_KEY` like `/status`, and is open when no key is set.

| Metric | Type | Labels | What it says |
| --- | --- | --- | --- |
| `holywhisper_jobs_queued`, `holywhisper_jobs_running` | gauge | | The queued and active counts `/status` shows. Transcriptions past the first 40, and detections past the first 40, aren't in them until they get a thread. |
| `holywhisper_jobs_total` | counter | `type`, `result` | Jobs ended: `completed`, `failed`, or `cancelled` when the client disconnected first. Jobs a stopping server drops are in the history only, because the counters end with it. |
| `holywhisper_job_duration_seconds` | summary | `type`, `engine`, `device` | Time completed jobs took without their queue time, as in the history (`_sum` and `_count`). A job that has to load the model first takes longer by that. |
| `holywhisper_job_audio_seconds_total` | counter | `type`, `engine`, `device` | Length of the files of completed jobs. Language detection listens to only part of a file, so leave it out of a speed figure. |
| `holywhisper_unit_busy_seconds_total` | counter | `unit` | Time jobs have held each unit, model loading included. |

`type` is `transcription`, `translation`, `language_detection` or `other`, which is a detection that shared the answer of an identical one still running. `device` is where the unit really decodes. No label holds a file name, path, title or language. Counters start again at 0 when the service restarts, which Prometheus expects.

```yaml
scrape_configs:
  - job_name: holywhisper
    authorization:
      credentials: <API_KEY>  # leave authorization out when API_KEY isn't set
    static_configs:
      - targets: ["holywhisper:9000"]
```

`rate(holywhisper_unit_busy_seconds_total[5m])` is each unit's busy share, from 0 to 1.

### `POST /detect-language`

Detect audio language with **High Priority**. All ingested audio is automatically standardized to **16kHz, mono, 16-bit PCM WAV** before entering the voting consensus, ensuring maximum compatibility across Intel iGPU/NPU and NVIDIA backends.

`/detectlang` is a compatibility alias with identical behavior.

**Concurrency Semantics**:

- Priority requests can run in parallel across multiple accelerators when units are available or borrowed.
- Under hardware saturation, detect-language can preempt standard ASR work at cooperative checkpoints.
- Priority synchronization waits remain indefinite under saturation and do not fail just because a scheduler timeout elapses; requests stay queued until handoff is available.

**Parameters**: `audio_file` (upload) OR `local_path` (server path). `file` is another name for `audio_file`, and `video_file` and `encode` work as on [`/asr`](#post-asr).
With `start_ms` and `end_ms` in the query, only that part of the film is listened to, on the track `audio_stream` names. See [A part of a film](#a-part-of-a-film).

**Success Response (JSON)**:

| Field | Type | Description |
| :--- | :--- | :--- |
| `detected_language` | string | ISO 639-1 code (e.g. `en`), or `und` when no language was heard |
| `language`, `language_code` | string | The same code again |
| `confidence` | float | 0.0 to 1.0 confidence score. `INTEL-WHISPER` can't tell how sure it is, see below |
| `segments_processed` | int | How many samples of the file were checked |
| `voting_details` | dict | Weights for all detected candidates. Missing when the samples gave no clear answer and the file was checked in one piece |
| `multilingual_suspected` | bool | `true` when the samples named more than one language. Missing when `voting_details` is |
| `performance` | dict | Seconds spent: `inference_sec`, and with `voting_details` also `queue_sec`, `montage_sec` and `isolation_sec` |

With no speech found, a film without a sound track (a part of one gets a `422`), or a file FFmpeg can't read at all, the answer is `und` (undetermined) with a confidence of 0.0. Bazarr then takes no language from it. Up to 2.1 the answer was `en`. Of a film that is cut off, the part that can still be read is checked. When the check itself fails, the answer is an error instead: a `503` if the film's folder gives a read error, and a `500` if the engine or the search for speech fails.

On `INTEL-WHISPER` every sample with speech counts as 1.0, right or wrong. The answer's `confidence` is then the share of the speech whose samples named that language, and always 1.0 when they all agree or there was only one. A file or part of up to two minutes is one sample, one of up to 20 minutes is five. So ask for more than one part before you rely on a short one.

**Observability**: Task status is visible on the dashboard with a `translate` icon and `/detect-language` label. The history keeps the request fields this route reads and the caller's `User-Agent`, up to 500 characters of each. A path of more than 4,096 characters is refused with `400`.

```bash
curl -X POST -F "audio_file=@movie.mp4" http://localhost:9000/detect-language

# Alias (same behavior)
curl -X POST -F "audio_file=@movie.mp4" http://localhost:9000/detectlang
```

### `POST /asr`

Transcribe audio to SRT/VTT/JSON. All incoming media is automatically standardized to **16kHz Mono WAV** via an optimized FFmpeg pipeline before inference.

**Concurrency Semantics**:

- Transcriptions start in the order they came, except that one of up to `SHORT_REQUEST_MAX_SEC` (130 s) of audio goes ahead of the longer ones that wait, three in a row at most. `SHORT_REQUESTS_FIRST=off` keeps the order they came in. It works for the first 40 transcriptions, the running ones included. `tasks` in `/status` stays sorted by arrival, so it doesn't show who is next.
- ASR can be temporarily paused/resumed to honor queued high-priority detect-language requests. A vocal isolation can only start over after such a pause, so each transcription gives it up once at most. A detection that comes after that takes another unit, or waits until the isolation is done and goes before the transcript.
- Cooperative preemption checkpoints exist before vocal separation, during HQ-prep FFmpeg progress, and before inference starts.
- Hardware acquisition waits until a unit is available; scheduler timeouts do not terminate queued work.
- A transcription whose client disconnects (a timeout, usually) leaves the queue, or stops at its next segment or stage, and shows as Cancelled in the history. Vocal isolation notices it only between pieces, so the unit first finishes the piece it is on (`UVR_CHUNK_DURATION`, 600 s of audio by default). Once the transcript is made, it finishes. A language detection stops the same way, but not one for a `local_path`: such requests for the same file share one answer, so it runs to its end. Behind a proxy that keeps its own connection open, the disconnect isn't seen.
- Stopping the server (`docker stop`, an update) cancels every job the same way and closes its connection without an answer, so a client such as Bazarr sends it again. The log names the dropped jobs. Seven seconds after the stop the process ends anyway, whatever a job is still doing, and up to one more goes to the history, within the 10 that Docker allows. With a shorter limit (`--stop-timeout`, `stop_grace_period`), Docker may kill the server first. The client then loses its connection just the same, but the job can be missing from the history. A file that is still being uploaded isn't a job yet: its connection closes too, but neither the log nor the history has it.

**Input Precedence**:

- If `local_path` is readable inside the service container (volume mapping works), the request uses that path directly and skips upload materialization.
- If `local_path` is unavailable, a readable `video_file` inside the approved roots is used directly without upload materialization.
- Media volume mounts are optional. When neither mapped path resolves, the uploaded `audio_file` is materialized under a writable temp dir (`TEMP_DIR`, falling back to `PERSISTENT_TEMP_DIR` if needed).
- If neither path is usable, the service falls back to the uploaded payload (`audio_file`/`file`) when present.
- With `start_ms` and `end_ms` in the query, the server reads only that part of the film and never uses an upload. See [A part of a film](#a-part-of-a-film).

**Approved roots**. A `local_path` or `video_file` is only read when it resolves under an
approved root, so this is what a request may ask the service to open on its behalf. Client paths
are limited to media roots. The roots are anything listed in `WHISPER_APPROVED_ROOTS`
(comma-separated) and, by default, every non-system bind mount the container has, which is what
makes a mounted media library work without further configuration. The auto-approved mounts are
named in a startup log line. Set `WHISPER_AUTO_APPROVE_MOUNTS=false` to drop that source and
confine local-path reads to `WHISPER_APPROVED_ROOTS`. Deployments that rely on local-path
optimisation must then list their media roots explicitly.

The service's own directories are never readable this way, even when a root contains them or a
mount covers them. That covers the data, state and log directories, the model cache, the models
baked into the image (`/app/system_models`) and the legacy `/models/whisper-openvino` mount, the
temp directories (`WHISPER_TEMP_DIR`, which defaults to `<system temp>/whisper`, and the
persistent temp), the preprocessing cache, the runtime fallback folders and the working directory.
The check runs on the resolved path, so a symlink from a media folder into one of them is refused
too. Uploads the service saves itself are handled separately and aren't affected.

**Parameters**, in the query or the form. The query wins when both have one, except for `video_file`, where the form wins:

| Param | Type | Default | Description |
| ------- | ------ | --------- | ------------- |
| `audio_file` | file | - | Binary upload |
| `local_path` | string | - | Server file path (faster) |
| `video_file` | string | - | Server file path, used when `local_path` can't be read |
| `task` | string | `transcribe` | `transcribe` or `translate` |
| `language` | string | auto | Source language, as a two-letter or three-letter code (`en`, `eng`), with or without a region (`en-US`). `source_lang` is accepted as an alias. With a code Whisper doesn't know, the language is detected. Send it if you know it, that's quicker: without it the server listens to a sample first and then asks for the language of each stretch of speech, so that it can follow a change. On an Arc A380, pieces of 90 seconds took 15 to 20 s without the language and 5 to 6 s with it. With the language set, `task=transcribe` writes everything in that language, unless `force_transcription` is on |
| `force_transcription` | bool | config | For a film that switches language: transcribe the file's language and translate the other passages into English. Overrides `ASR_FORCE_TRANSCRIPTION` for this request. |
| `output` | string | `srt` | `srt`, `vtt`, `txt`, `tsv`, or `json`. `response_format` is accepted as an alias (OpenAI-compatible clients send this name); its `text` and `verbose_json` values map to `txt` and `json` respectively. It wins when both are sent. On `/asr` any other value gives `srt`. |
| `initial_prompt` | string | `INITIAL_PROMPT` | Context prompt to guide transcription. It only reaches the first 30 seconds of a file on `FASTER-WHISPER`, and the first 30 seconds of each part of `INTEL_ASR_CHUNK_DURATION` (five minutes by default) on `INTEL-WHISPER` ([TUNING.md](TUNING.md#initial-prompt)). Without one the server's `INITIAL_PROMPT` applies, which is empty by default. `prompt` is accepted as an alias (the field name OpenAI SDKs send); `initial_prompt` takes precedence if both are provided. |
| `vad_filter` | bool | `true` | Enable Voice Activity Detection filtering. On `INTEL-WHISPER`, segment times are corrected only when this is on, `INTEL_SEGMENT_TIMING` is on (the default), and VAD succeeded; otherwise they are the decoder's own. |
| `word_timestamps` | bool | `false` | Include word-level timestamps. On `INTEL-WHISPER` this needs `INTEL_WORD_TIMESTAMPS=true` on the server; without it the response carries segment timings only. A JSON answer that carries words also has a top-level `word_timing` naming how the word times were made: `dtw` (Whisper's cross-attention alignment: `INTEL-WHISPER`, `FASTER-WHISPER`, and the Whisper companion that takes the `PARAKEET` requests its own model can't), `asr` (the model's own token timestamps: `PARAKEET` on its own model) or `mixed` (a `PARAKEET` answer whose language runs went to both its own model and the companion; each segment with words then has its own `word_timing`, `dtw` or `asr`). DTW word times run early by a steady amount (about 0.17 s). An answer with DTW words from `INTEL-WHISPER` or `FASTER-WHISPER` (the companion included) also has `word_lead_corrected_sec`: the lead already added back to its word times (`INTEL_WORD_LEAD_SEC` or `FW_WORD_LEAD_SEC`, else the model's own, the most any word moved, since a word near the end of its audio moves less; `0` when that correction is off), so a client that corrects word times itself doesn't do it twice. A client correcting DTW words adds `max(0, 0.17 - word_lead_corrected_sec)` when `word_timing` is `dtw` or absent (absent means a server without the field; those are DTW), treating a missing `word_lead_corrected_sec` as 0, and nothing for `asr`; for `mixed` it goes by each segment's `word_timing`. |
| `subtitle_highlight_words` | bool | config | Highlight active word in SRT/VTT (enables `word_timestamps` automatically). Overrides `SUBTITLE_HIGHLIGHT_WORDS` (off by default) for this request. |
| `max_line_width` | int | - | Max characters per subtitle line. When omitted, `/asr` lays SRT/VTT out itself (42 characters, 2 lines, see below) |
| `max_line_count` | int | - | Max lines per subtitle block |
| `clean_audio` | bool | - | Enable/disable vocal isolation. Canonical parameter: overrides `vocal_separation` and `enable_vocal_separation`. If omitted, falls back to `ENABLE_VOCAL_SEPARATION`. |
| `selective_isolation` | float | - | 0–1: on a request that isolates vocals, isolate only the stretches where the sound tagger hears music at or above this probability; `0` isolates the whole file. Overrides `SELECTIVE_ISOLATION_MUSIC` for this request. A number below 0 counts as 0 and one above 1 as 1. Unreadable values are ignored. |
| `sung_lines` | string | - | `auto`, `always` or `never` (or `false`): this request's handling of sung lines, in place of the server's `SUNG_LINES`. With `auto`, a request that isolates vocals (`clean_audio=true`, or `clean_audio` left out on a server with `ENABLE_VOCAL_SEPARATION=true`) and is at least `SUNG_LINES_MIN_AUDIO_SEC` long gets every sung line flagged (on a server with `SUNG_LINES_DROP_BACKGROUND=true`: scene singing flagged, background songs dropped, and some unmatched lines kept unflagged by the speech and short-run guards), and any other request is left as decoded; `always` flags every sung line and drops nothing. In a JSON answer, a kept sung segment carries `sung: true`, and `scene: true` when its voice matched one of the file's dialogue speakers (only with `SUNG_LINES_DROP_BACKGROUND=true`); the text stays plain. SRT, VTT, TXT and TSV write it between music notes (`♪ … ♪`) unless `SUNG_LINES_MARKS=false`. Any other value is ignored. |
| `encode` | bool | `true` | When `false` (or `0`, `no`, `off`), the input is treated as raw 16 kHz mono s16le PCM (Bazarr compatibility); FFmpeg still runs, using the raw-PCM input flags instead of format auto-detection. An upload that begins like a WAV, AVI, Matroska, WebM, Ogg, FLAC, MP4 or tagged MP3 file is read as that file all the same |

A `bool` is on with `true`, `1`, `yes` or `on`, in upper or lower case. An empty one counts as not sent, and any other value is off (`encode` has its own rule).

**Bazarr raw PCM (`encode=false`)**:

- Bazarr may send pre-standardized PCM with `encode=false`.
- The service still runs FFmpeg in that case, passing the raw-PCM format flags (`-f s16le -ar 16000 -ac 1`) so the headerless input can be decoded — this differs from `encode=true` only in the flags passed to FFmpeg, not in whether FFmpeg runs.
- `encode=true` (default) runs the normal FFmpeg standardization path to 16 kHz mono WAV with format auto-detection.
- A readable `local_path` or `video_file` is treated as the original media container and takes precedence over a bypassed upload. Raw-PCM flags are cleared for that mapped path so FFmpeg uses container auto-detection rather than interpreting it as headerless PCM.

**Vocal Isolation (`clean_audio`) precedence**:

When using vocal isolation (UVR), the request parameter precedence is:

1. `clean_audio` (canonical, when explicitly provided)
2. `vocal_separation` (legacy alias)
3. `enable_vocal_separation` (legacy alias)
4. `ENABLE_VOCAL_SEPARATION` (runtime default when no request params are provided)

This precedence only controls whether the vocal isolation/prep stage runs; it does not change the `encode` raw-PCM behavior.

**Skipped isolation (`isolation_skipped`)**: When a request asks for isolation and it's skipped or fails, the original sound is transcribed, and the answer is still a `200`. The JSON answer, and the task in `/status` while it's transcribed, then have `isolation_skipped` with the reason: `disk_full`, `conversion_failed` (FFmpeg couldn't prepare the sound), `no_separator` (the unit has none) or `separation_failed` (anything else, the server's log says more). The field is missing when isolation ran, wasn't asked for, or `selective_isolation` found no music. `GET /history` has `"isolation": "skipped"` and the full reason in `isolation_skip_reason`. In the other steps a full disk is a [`503`](#error-responses).

When the card fails, or its memory is full, the isolation can start over on the processor. The voice is as good, but a film can take hours. `GET /history` then has `"isolation": "cpu"` and the reason in `isolation_cpu_reason`, and so has a job that still runs in `GET /system/tasks/{task_id}`. The dashboard shows both cases on the job's row.

**Subtitle Customization**:
Use `max_line_width` and `max_line_count` to control subtitle layout for SRT and VTT formats:

- `max_line_width=42` wraps text at 42 characters per line.
- `max_line_count=2` limits each subtitle block to 2 lines maximum.
- Japanese, Chinese, Thai, Lao, Khmer and Burmese text is wrapped between characters, and every character counts as one. `max_line_count` cuts nothing there: a text with any of these characters keeps all its lines, unless it is Korean.

When a request sets no `max_line_width` and doesn't ask for word highlighting (Bazarr does neither), `/asr` lays the SRT/VTT cues out itself (`SUBTITLE_DEFAULT_LAYOUT`, on by default), following common professional subtitle rules. The limits below are configurable defaults, applied as far as the cue spacing and the words allow:

- **Lines:** at most `SUBTITLE_MAX_LINES` (2) of `SUBTITLE_MAX_LINE_WIDTH` (42) characters, or the request's `max_line_count`.
  - A single word longer than the line gets a line of its own.
  - Text that fits one line stays on one line. A two-line cue is balanced and slightly bottom-heavy.
  - Lines are broken at punctuation or between phrases where possible; breaks right after an article or a preposition are avoided.
  - Japanese, Chinese, Thai, Lao, Khmer and Burmese are written without spaces, so their text is broken between the engine's words when it returned words that spell the text, else at punctuation and between characters. No space is added, also where a short line is joined with the next one, but for Thai, Lao, Khmer and Burmese, which put one between sentences. A line never starts with closing punctuation or ends with opening punctuation, and Latin words, numbers and katakana names stay whole. Only katakana longer than a line, such as a drawn-out scream, is broken.
  - For their width, a full-width character counts as 2.6 and a Thai, Lao, Khmer or Burmese one as 1.2, vowel and tone marks as nothing. The default 42 is then 16 Japanese or Chinese characters or 35 Thai ones, and 20 characters per second is 7.6 Japanese or Chinese ones. Korean uses spaces and is laid out like English.
  - Thai, Lao, Khmer and Burmese text is broken at its own spaces where that fits. A stretch longer than a line can be broken inside a word, since nothing in the text shows where its words end.
- **Cues:** a segment that doesn't fit is split into more cues at word boundaries, never cut.
  - Breaks are chosen over the whole segment: evenly filled cues, broken at a sentence end, else a clause end, else before a conjunction or preposition. Abbreviations such as "U.S." don't count as sentence ends.
  - When word timings are available, each cue is timed from its words, and a segment whose speech runs past `SUBTITLE_MAX_DURATION` (5 s) is split by time too. A long pause inside a segment counts there, so the words around it can be cut into very short cues. A cue of one or two words, or one said in under `SUBTITLE_MIN_DURATION` (1 s), is then joined with its neighbour where both fit one cue, but never over a pause of more than 0.5 s or a sentence end. In a language written without spaces, a word there is what stands between two possible breaks, in Japanese mostly one to three characters. Otherwise cues are timed by their share of the characters.
  - With `SUBTITLE_LAYOUT_WORDS` on (`auto`, the default, means `ASR_ENGINE=INTEL-WHISPER` with `INTEL_WORD_TIMESTAMPS=true`, or `FASTER-WHISPER` outside hybrid mode; `true` means every engine), `/asr` asks the engine for word timings itself for a request it lays out, unless the request sets `word_timestamps=false`. The first cue then starts at its first word, never before the decoder's segment, and the last keeps the segment's end. On `FASTER-WHISPER` a first word said before a pause can come late, because faster-whisper puts it after the pause; its cue then starts 0.3 s before the place where the speech scan last heard somebody start to speak, because the scan hears a start that much late. It doesn't run into the cue before or last longer than `SUBTITLE_MAX_DURATION`. A place more than 1.5 s before the first word doesn't count, since it belongs to another sound. On `INTEL-WHISPER` two kinds of late lines are put right in the same way: one whose first word was put after a pause, and one whose segment starts after its first word was said. Such a line goes back by at most 1.5 s, and never to before the last word of the line ahead of it. A third kind goes back by up to 3 s: its first word was said alone ("Well, ... I don't know") and put right before the second one, and the speech scan heard somebody before the pause where no line has a word. Now and then the repair takes another speaker's voice for its own and comes up too early. `SUBTITLE_REPAIR_LATE_STARTS=false` switches this off for both engines. The other way round, `FASTER-WHISPER` sometimes leaves the first word of a line before a long pause, so the word stands alone long before the rest, or the whole line comes too early. That word goes to right before the second one. It has to start with a capital letter and stand at least 2 s before the next word. With a mark after it, a comma too, the word stays, except a title such as Mr. The speech scan must have heard nobody where it stands, and somebody where the line goes on. `SUBTITLE_REPAIR_EARLY_STARTS=false` switches that off. The word times in a JSON answer stay the engine's own. A request without that scan (`vad_filter=false` with a named language) and lines from `PARAKEET`'s Whisper companion keep the late start. The word pass costs about 7% on an Arc A380. Engines without word timings fall back to the character share. A request that asks for word timings itself gets word-timed cues either way.
- **Times:** cues are sorted by start.
  - A cue targets 1–5 s (`SUBTITLE_MIN_DURATION`, `SUBTITLE_MAX_DURATION`) and at most `SUBTITLE_MAX_CPS` (20) characters per second. It is held longer only as far as the next cue allows, so a cue followed closely by another can stay under 1 s.
  - A cue ends `SUBTITLE_MIN_GAP` (84 ms, two frames at 24 fps) before the next one starts. The only exception is a cue whose successor starts at the same moment.
- **Merging:** a one-line cue the next cue leaves no time for (under 1 s plus the gap) is joined with that next one-line cue as a two-line cue. That happens only when the pair lasts at most 5 s.
- **Readability rules:** four more rules, all on by default. `SUBTITLE_READABILITY=off` switches them off, and a list such as `pauses,hold` switches on just the ones it names.
  - `pauses`: a pause of up to 0.5 s after the gap is closed. The cue stays up until the gap, within `SUBTITLE_MAX_DURATION`, so the text doesn't blink off between two lines. Starts don't move. Before a line whose late start is put right (`SUBTITLE_REPAIR_LATE_STARTS`) the cue goes off for the right start, once its last word is over and it was up for 0.8 s.
  - `hold`: with room, a short cue is held to 1.2 times `SUBTITLE_MIN_DURATION`, not just to the minimum. Every cue stays up 0.3 s after its last word, because word times often end before the word does. Without word times that counts from the segment's end.
  - `fragments`: a cue the next one leaves under 0.4 s is joined with it also when that one has two lines, if the two fit two lines together. The next one's text then comes up to half a second early.
  - `phrases`: the decoder's segments can end in the middle of a phrase. Up to three words at the end of one then move to the first cue of the next, so "We left the" and "house at noon." don't stand apart. They show when they're said. Both cues need word timings, less than a second between them, and no capital letter after the break but the one of "I". A next cue that begins with a dash, a music note or a bracket is left alone. English lines only.
  - What `pauses` and `hold` add stops `SUBTITLE_MIN_GAP` before somebody starts to speak again, also when that speech has no line of its own. The times come from the speech scan of the decode, so a request without one goes without this stop (`vad_filter=false` with a named language, except on `INTEL-WHISPER`, which scans anyway). The next cue's start, `SUBTITLE_MAX_DURATION` and the time a line needs to be read come first, as always.
  - Before 2.2 there were no such rules. After an upgrade the same film's lines stay up a little longer and go off in the middle of a word less often, there are fewer short blinks between them, and a few very short lines share a cue with the next one. No words change. `phrases` is new in the version after 2.3. `off` takes only these four rules away. The joining of short cues around a long pause (see **Cues**) is new in 2.2 as well and has no switch. The earlier start of a line that its engine timed late is new too, and `SUBTITLE_REPAIR_LATE_STARTS=false` switches it off. Since 2.3 a line whose first word was left before a pause starts later, and `SUBTITLE_REPAIR_EARLY_STARTS=false` switches that off. All three only happen where cues are timed from words. On an NVIDIA GPU the server asks for word timings itself since 2.2, so there it takes `SUBTITLE_LAYOUT_WORDS=false` as well to get the layout of 2.1.
- **Promo card:** it lasts `SUBTITLE_PROMO_DURATION` (3 s) but ends no later than the first cue's start, and is left out if that leaves it less than the minimum duration.

A request that sets `max_line_width` gets the old behaviour: one cue per segment, wrapped as asked. Since 2.2 text in the languages without spaces is wrapped as well, where it used to be one long line. Word highlighting (`subtitle_highlight_words`) is never laid out.

**Subtitle Filename & Plex AI Tagging**:
All subtitle responses are returned with a structured filename of the form `<source>.<language>-ai.<format>` (e.g. `movie.en-ai.srt`, `episode.es-ai.vtt`). The `-ai` regional suffix uses the ISO 3166-1 country code for **Anguilla** (`AI`), which Plex maps via its regional layout parser to display as **`<Language> (AI)`** — e.g. `English (AI)`, `Spanish (AI)`. This correctly labels both transcriptions and translations in all target languages without falling back to `xx (Unknown)`.

**Observability**:

- **Live Stream**: Monitor progress via real-time SRT stream on the dashboard.
- **Persistence**: Completed transcriptions are saved to persistent history for download.
- **Hardware Selection Log**: Before inference begins, the runtime logs which hardware unit (`unit_id`) will execute the transcription/translation task.
- **Performance Auditing**: JSON responses include a `performance` object with `queue_sec`, `isolation_sec`, and `inference_sec`.
- **Iconography**: Identified on the dashboard with a `record_voice_over` icon and `/asr` label.

**Error Codes**:

- `400`: Something in the request to fix, such as no audio, an empty upload, a path the server can't read, or a file FFmpeg can't read.
- `413`: Too much was sent, with `"reason": "too_large"`. The message names the limit and the way out.
  - An upload over `MAX_UPLOAD_GB` (50 GB) is refused before it's read when the request says its size, and otherwise as soon as it's over. A client that is still sending may only see the connection end. The server's log has the message too.
  - Audio over `MAX_AUDIO_HOURS` (72 hours) is refused whole, also for a file the server reads itself. The server measures the converted sound, because the length a file says it has can be wrong. So the answer comes after the conversion. `/detect-language` has no such limit. It listens to samples first, and to the whole file when they give no answer.
  - All the text of one request, a JSON body or the fields of a form without the file, may be 1 MB.
  - A form may have 10 files and 100 fields. With more of them the answer is a `400`.
- `507`: The server's disk surely has no room for the upload, with `"reason": "no_disk_space"` and the size that fits now.
- `503`: The engine isn't initialised. `/asr` says so in JSON, `/detect-language` in plain text. During the first model download, requests wait in the queue instead.
  Also when the server opened the film by its path and the film's folder gave a read error on the way. The film is fine, so try again later.
  The same goes for a folder that hasn't answered for 30 seconds, when the request has no upload to use instead.
  And when the server's temp folder and its disk are full. The answer then has `"reason": "no_temp_space"` too, except when the space only runs out during a language detection itself.

```bash
# Local file (fast)
curl -X POST "http://localhost:9000/asr?local_path=/movies/avatar.mkv&language=en"

# Upload
curl -X POST -F "audio_file=@video.mp4" http://localhost:9000/asr

# With custom subtitles
curl -X POST -F "audio_file=@video.mp4" "http://localhost:9000/asr?output=vtt&max_line_width=42&max_line_count=2"

# With ASR tuning
curl -X POST -F "audio_file=@video.mp4" "http://localhost:9000/asr?initial_prompt=Medical%20terminology&vad_filter=true&word_timestamps=true"
```

#### A part of a film

When the server can read your library itself, a client can ask for one part of a film without uploading anything. Put these next to `local_path` in the query. They aren't read from the form.

| Param | Type | Default | Description |
| --- | --- | --- | --- |
| `start_ms`, `end_ms` | int | - | Where the part begins and ends, in milliseconds from zero on the film's own clock. At most 15 minutes. An end past the film's is moved back to it. |
| `audio_stream` | int | `0` | Which audio track, counted among the audio tracks only. |

- **The times in the answer count from `start_ms`.** Add it to get the film's times.
- **The answer says what was read.** The `X-Window` header has `{"start_ms": 60000, "end_ms": 180000, "audio_stream": 0, "file_size": 7340032}`, and a JSON answer has the same under `window`. Compare `end_ms` and `file_size` with yours to notice a shorter film or another file.
- **The language isn't used to choose the track,** as it is for a whole film. Sound that starts late or has holes is filled with silence, so the times stay right. The answer doesn't say where.
- **Check first that the server can do it.** `GET /status` has `path_window` in `features`. An older server ignores `start_ms` and takes the whole film. All of this holds for `/detect-language` and `/detectlang` too.
- **Temp space:** the part is cut into a WAV in the temp dir before its job waits for its turn, about 70 MB for two minutes of 5.1 sound. Four are cut at the same moment, but there is no limit on how many finished ones wait.

| Status | `error` | When |
| --- | --- | --- |
| `400` | what to fix | A number that isn't whole, a start at or after the end, more than 15 minutes, no `local_path` in the query, a start past the film's end, or sound FFmpeg can't read |
| `404` | `The film can't be read.` with `"reason": "not_readable"` | The film is missing, isn't a film, lies outside the approved roots, or was replaced while it was read. The answer doesn't say which. |
| `404` | the same with `"reason": "folder_not_answering"` | The folder gave a read error, hasn't answered for 30 seconds, or was far too slow. A healthy folder that needs more than 30 seconds for one step counts too. While it hangs, further requests for it are refused at once and other folders go on. Try again later. |
| `422` | `The film has no audio track 3.` | `audio_stream` is too high |
| `503` | `The server's temp folder is full.` with `"reason": "no_temp_space"` | The temp folder and its disk are full |

```bash
# Minutes 10 to 12 of the second audio track
curl -X POST "http://localhost:9000/asr?local_path=/movies/avatar.mkv&start_ms=600000&end_ms=720000&audio_stream=1&language=en"
```

### `POST /v1/audio/translations`

OpenAI-compatible translation endpoint. Transcribes like `/asr` with `task=translate` and accepts the same parameters. The answer follows OpenAI, see [below](#openai-answers).

### `POST /v1/audio/transcriptions`

OpenAI-compatible transcription endpoint. Transcribes like `/asr` and accepts the same parameters. The answer follows OpenAI, see [below](#openai-answers).

**OpenAI SDK compatibility**: both endpoints accept the multipart field name `file` (OpenAI SDKs' upload field) as an alias for `audio_file` (Bazarr's field name) — if both are sent in the same request, `audio_file` takes precedence. They also accept `model` (any value; the service has one active model and the field is accepted but not used to select it), `prompt` (alias for `initial_prompt`), and `response_format` (alias for `output`, including the OpenAI-spec values `text` and `verbose_json`). `temperature`, `timestamp_granularities[]`, and `stream` are accepted and ignored — sending them (as most OpenAI client libraries do by default) will not fail the request.

#### OpenAI answers

Both endpoints answer in the shapes [OpenAI documents](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create). `/asr` is different: its default is SRT, and `text` in its JSON holds the SRT.

| `response_format` | Answer |
| :--- | :--- |
| none, or `json` | JSON. `text` is the plain transcript in one line, without numbers and times. Lines are joined with a space, two Japanese or Chinese ones without. |
| `verbose_json` | The same JSON with `task`, `language` (the English name, such as `german`, and always `english` for a translation), `duration` in seconds, and an `id` in each of the `segments`. With `word_timestamps=true` it also has a list of all `words`. |
| `text` | Plain text, one line per segment. |
| `srt`, `vtt` | Subtitles, laid out as on `/asr`. |

These things differ from OpenAI:

- Both JSON answers have extra fields: the rest of `/asr`'s JSON, such as `performance` and `segment_languages`. In `json` that includes `segments`, and `language` as a code (`de`), which stays the spoken language for a translation.
- A segment in `verbose_json` has no `seek`, `tokens`, `temperature`, `avg_logprob`, `compression_ratio` or `no_speech_prob`.
- `usage` and `logprobs` are never there, and nothing is streamed.
- A `response_format` the server doesn't know, `diarized_json` included, gives JSON instead of an error. `txt` and `tsv` work too, and so does `output` as another name for `response_format`.
- An error is `{"error": "<message>"}`, where OpenAI's `error` is an object.

---

## Error responses

The transcription and language-detection routes (`/asr`, `/v1/audio/*`, `/detect-language` and its `/detectlang` alias) and, for the exceptions they handle, the log download and the settings update (`GET /logs/download`, `POST /system/settings`) turn an exception into JSON, `{"error": "<message>"}`, with the HTTP status below. Other refusals keep their own bodies, such as authentication, request validation, size limits, a route's own 404 for an unknown id, or the log download's `Log file not found` when no log file exists yet (no exception and nothing internal in it). [A part of a film](#a-part-of-a-film) has more codes of its own.

| status | when | message |
| --- | --- | --- |
| `400` | something the caller can fix, such as an empty upload, a path the server can't read, or `task=translate` on a server that can't translate; transcription and language detection only | what to fix |
| `404` | a file the server needs is missing (`FileNotFoundError`). A path in the request that isn't there, with no upload beside it, answers `400` | `Not found (error id 1a2b3c4d)` |
| `413` | an upload, its audio or its text over the server's limit, with `"reason": "too_large"`, see [`/asr`](#post-asr). The limits on an upload's size and on text count for every route | the limit and the way out |
| `500` | anything else | `Service error (error id 1a2b3c4d)` |
| `503` | the engine isn't initialised, the film's folder gave a read error or didn't answer for 30 seconds, or the server's temp folder and its disk are full (mostly with `"reason": "no_temp_space"`, see [`/asr`](#post-asr)); transcription and language detection only | what happened; in plain text from language detection when the engine isn't initialised |
| `507` | the server's disk has no room for the upload, with `"reason": "no_disk_space"` | the upload's size and the largest that fits now |

Since 2026-12-15, `404` and `500` bodies carry no exception text: it could name internal paths. The 8-character error id appears in the service log: a `500` at ERROR with the full exception and traceback; a `404`, a client-side condition, at WARNING with the exception (its traceback at DEBUG). Quote it when reporting a problem. Before that change, those bodies were `Service Error: <exception>` and the bare exception text.

## System Management Endpoints

### `GET /analytics`

Returns cumulative and daily breakdown of task counts and durations separated by category (`asr`, `detectlang`, and `audio`). Only completed jobs count, not failed or cancelled ones. When accessed via browser (`Accept: text/html`), renders a dedicated analytics dashboard with interactive charts and an **Export Data** action that downloads the currently rendered analytics payload as JSON.

```bash
# JSON response
curl http://localhost:9000/analytics

# HTML dashboard (open in browser)
http://localhost:9000/analytics
```

#### JSON Response Schema

The response contains structured cumulative and daily statistics. Each breakdown segments tasks and processing durations (seconds) into three categories corresponding to endpoint scopes:

- `asr`: Transcription tasks triggered via `/asr`.
- `detectlang`: Language ID tasks triggered via `/detect-language`.
- `audio`: OpenAI-compatible transcription or translation calls under `/v1/audio/...`.

**Example Payload**:

```json
{
  "cumulative": {
    "all_time": 150.0,
    "today": 150.0,
    "this_month": 150.0,
    "this_year": 150.0,
    "count_all_time": 3,
    "count_today": 3,
    "asr": {
      "count": 1,
      "duration": 60.0
    },
    "detectlang": {
      "count": 1,
      "duration": 40.0
    },
    "audio": {
      "count": 1,
      "duration": 50.0
    }
  },
  "daily": {
    "2026-06-21": {
      "count": 3,
      "duration": 150.0,
      "asr": {
        "count": 1,
        "duration": 60.0
      },
      "detectlang": {
        "count": 1,
        "duration": 40.0
      },
      "audio": {
        "count": 1,
        "duration": 50.0
      }
    }
  }
}
```

### `GET/POST /system/settings`

View the settings, or change how long telemetry and logs are kept. A change lasts until the container restarts.

**GET**: Returns current configuration values (`ASR_MODEL`, `ASR_DEVICE`, `ASR_ENGINE`, `TELEMETRY_RETENTION_HOURS`, and `LOG_RETENTION_DAYS`).

**POST** (JSON body):

| Field | Type | Description |
| :--- | :--- | :--- |
| `telemetry_retention_hours` | int | Telemetry history retention, 1–720 hours |
| `log_retention_days` | int | Log file retention period, 1–90 days |

A value outside its range, an empty body or one that isn't a JSON object answers `400`, and nothing in it is applied.

The model and the device are fixed at start. A request with `ASR_MODEL` or `ASR_DEVICE` answers `400`, and nothing in it is applied. Set them in the container's environment and restart it.

```bash
# View settings
curl -H "X-API-Key: <ADMIN_KEY>" http://localhost:9000/system/settings

# Keep telemetry for 48 hours
curl -X POST -H "Content-Type: application/json" -H "X-API-Key: <ADMIN_KEY>" \
  -d '{"telemetry_retention_hours": 48}' http://localhost:9000/system/settings
```

### `GET /history`

Returns the 60 most recent finished tasks (up to 1000 are kept on disk), with their
transcripts, logs and caller details. `/system/history` is an alias. It needs the admin key when
`ADMIN_API_KEY` is set, otherwise the `API_KEY` when that's set, and with neither it answers only a
request whose `Origin` or `Referer` is [one of the server's own pages](#requests-from-web-pages-trusted_hosts).
Those headers can be forged by any client that isn't a browser, so set
`ADMIN_API_KEY` to keep the history private.

```bash
curl -H "X-API-Key: <ADMIN_KEY>" http://localhost:9000/history
```

### `GET /system/tasks/{task_id}`

One active task's `live_text`, which the dashboard's live section shows, and its `logs`. Same key check as
`/history`. An unknown or finished task answers 404.

### `POST /system/history/clear`

Purges all task records from the history manager. The analytics stay. If the history file can't be written, the answer is a `500` and
nothing is cleared. A history that an older release left in another folder isn't imported again afterwards. It stays there, and the log
names its path.

```bash
curl -X POST -H "X-API-Key: <ADMIN_KEY>" http://localhost:9000/system/history/clear
```

### `POST /system/telemetry/clear`

Clears the telemetry history behind the dashboard's charts.

```bash
curl -X POST -H "X-API-Key: <ADMIN_KEY>" http://localhost:9000/system/telemetry/clear
```

### `POST /system/cleanup`

Removes leftover temporary audio now instead of at the next start: uploads, converted audio and vocal stems in both temp folders (`WHISPER_TEMP_DIR` and its disk fallback). Only the app's own files older than 6 hours go. While jobs are waiting or running, a file must also be 6 hours older than the oldest of them, counted from when its upload came in, so a job never loses one. Log files older than `LOG_RETENTION_DAYS` go too.

```bash
curl -X POST -H "X-API-Key: <ADMIN_KEY>" http://localhost:9000/system/cleanup
```

### `GET /logs/download`

Downloads the system log file (`whisper_pro.log`) with forced flush-to-disk and zero-caching headers for guaranteed freshness. The log is read atomically into memory before the response is sent, preventing `RuntimeError: Response content longer than Content-Length` failures that could occur when the log file is written to during an active streaming download.

```bash
curl -H "X-API-Key: <ADMIN_KEY>" -O http://localhost:9000/logs/download
```

### `GET /help`

API discovery endpoint. Returns the main endpoints and a link to the Swagger documentation.

```bash
curl http://localhost:9000/help
```

### Other routes

| Route | What it answers |
| :--- | :--- |
| `GET /asr` | `ready` or `not_ready`, in plain text |
| `GET /dashboard` | the dashboard page |
| `GET /docs` | the Swagger page |
| `GET /system/stats` | the same as `/status` |
| `GET /system/analytics` | the same as `/analytics` |
| `GET/POST /settings` | the same as `/system/settings` |

---

## Security & Access Control

### Authentication (`API_KEY` & `ADMIN_API_KEY`)

When configured via environment variables, the service supports API key authentication:

- **`API_KEY`**: Secures transcription, language detection, status and `/metrics` endpoints. When `ADMIN_API_KEY` isn't set, it also secures everything listed for that key.
- **`ADMIN_API_KEY`**: Distinct administrative credential that must be set explicitly. Secures `/history`, `/system/history`, `/system/tasks/{task_id}`, `/settings`, `/system/settings`, `/system/history/clear`, `/system/telemetry/clear`, `/system/cleanup`, and `/logs/download`. With this key set, `API_KEY` doesn't open them.
- **On the dashboard**, type the keys in Settings. The page keeps them in its memory only, so type them again after a reload. Without an `ADMIN_API_KEY`, the API key alone is enough. With `API_KEY` set, the analytics report opens in a tab of its own and needs the dashboard's tab kept open.

Pass the key using either standard header:

```bash
# Using X-API-Key header
curl -H "X-API-Key: <KEY>" http://localhost:9000/status

# Using Authorization Bearer header
curl -H "Authorization: Bearer <KEY>" http://localhost:9000/status
```

Letters, digits and plain punctuation are safest in a key, because some clients can't send anything else in a header. A key with other characters works when the client sends it as UTF-8 or Latin-1.

### CORS Configuration (`CORS_ORIGINS` & `CORS_ALLOW_ALL`)

- **`CORS_ORIGINS`**: Comma-separated list of allowed cross-origin URLs (e.g. `http://localhost:3000,https://app.example.com`).
  - This controls what browsers are allowed to read (i.e. it affects CORS response headers such as `Access-Control-Allow-Origin` via CORSMiddleware).
- **`CORS_ALLOW_ALL`**: Set to `true` to enable wildcard CORS (`*`). `CORS_ORIGINS=*` does the same. Defaults to `false` for defense-in-depth against cross-origin data exfiltration.
  - Wildcard CORS does **not** disable administrative anti-CSRF protection.

### Requests from web pages (`TRUSTED_HOSTS`)

Where no key protects a route, the server looks at the page a request comes from, which browsers name in `Origin` or `Referer`:

- **New jobs** (`POST` to `/asr`, `/v1/audio/*`, `/detect-language`, `/detectlang`): a request that names a page needs one of the server's own pages. Programs such as Bazarr and the HolyArrs plugin name none, and need no setting. With wildcard CORS (`CORS_ALLOW_ALL=true`, or a `*` in `CORS_ORIGINS`) any page may start jobs.
- **Everything listed for `ADMIN_API_KEY`**: the request has to name a page, and it has to be one of the server's own.

A page is the server's own when one of these is true. Anything else gets a `403` that names the setting to change.

- It was opened at the address the request goes to, by an IP address, a name without a dot (`nas`), or a name ending in `.local`, `.lan`, `.home`, `.internal`, `.localdomain`, `.localhost`, `.home.arpa` or `.fritz.box`.
- It was opened at that address by https, and the request came by https too. The server takes the browser's word for that (`Sec-Fetch-Site: same-origin`) or the proxy's (`X-Forwarded-Proto: https`). A browser from before 2023 behind a proxy that sends neither needs `TRUSTED_HOSTS`.
- `TRUSTED_HOSTS` lists its name, for example `TRUSTED_HOSTS=whisper.example.org`. That's needed for a real domain name over plain http, such as a Tailscale name (`nas.example.ts.net`), and behind a proxy that doesn't pass on the name the page was opened at, or its port when that isn't the usual one (nginx with a bare `proxy_pass` passes on neither, see [SETUP.md](SETUP.md)). Write whole names with commas between them. An entry with a `*`, a port or `http://` is left out, and the log says so at startup.
- `CORS_ORIGINS` lists its address.

---

## Bazarr Integration

The README has [the setup steps](../README.md#connect-bazarr).

When Bazarr sends `encode=false` with an uploaded audio stream, the service expects raw 16 kHz mono s16le PCM and runs FFmpeg normalization using raw-PCM input flags. If a readable mapped `local_path` or `video_file` takes precedence, it is treated as a media container and uses FFmpeg format auto-detection instead.

Some Bazarr builds send the media path as a JSON object key (for example `{"/tv/show.mkv": ""}`) instead of a `local_path` field. The service recovers those paths for processing and dashboard history display, including failed tasks where history retains normalized request metadata, error payloads, and execution logs.

## Subtitle Edit Integration

1. Video → Audio-to-text (Whisper)
2. Provider: `OpenAI / Custom`
3. URL: `http://<IP>:9000/v1/audio/transcriptions`
