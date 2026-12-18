# HolyWhisper

A self-hosted Whisper server that writes subtitles from a video's audio. It's built for
[Bazarr](https://www.bazarr.media/)'s Whisper provider and the
[Whisper Subtitles](https://github.com/mandopatriot/whisper-subtitles) plugin for HolyArrs,
and it also speaks the OpenAI `/v1/audio/transcriptions` API. It runs on an Intel Arc GPU,
an NVIDIA GPU or the CPU: large-v3-turbo on an Intel GPU and the CPU, large-v3 on NVIDIA.

HolyWhisper builds on [Whisper Pro ASR](https://github.com/ventura8/Whisper-Pro-ASR) by
Sergiu Alexandrescu. The work was done in the
[mandopatriot/Whisper-Pro-ASR](https://github.com/mandopatriot/Whisper-Pro-ASR) fork, and the
full history of both is kept here.

## Highlights

- **Subtitles timed from the words.** Each cue starts on its first spoken word, and long lines
  are split where the speech pauses.
- **Fast on a small GPU.** large-v3-turbo on an Intel Arc A380 (6 GB) transcribes a two-hour
  film in about four minutes, with the worker at about 2 GB; with vocal isolation on, about 17 minutes.
- **Hears dialogue under music.** With vocal isolation on, the music and effects are
  separated out before decoding, so lines under a score aren't lost. Song lyrics come out
  marked with ♪.
- **Recovers instead of failing.** If the GPU runtime crashes partway through a film, the
  decode resumes from the last line it wrote; it doesn't return an error.
- **Bazarr-compatible.** The same `/asr` endpoint Bazarr's Whisper provider uses, plus
  language detection.
- **Private by default.** Your audio and transcripts stay on your server; the only outside
  traffic is the model download on first start. Error reporting sends nothing unless you set
  `SENTRY_DSN` to your own Sentry project.

## Quick start

The image is `ghcr.io/mandopatriot/holywhisper`. Container image names must be lowercase, so
it's `holywhisper` there, though the project is HolyWhisper. Pick the tag for your hardware
from the table below. Models download on first start into `./model_cache` (about 3 GB for an
Intel GPU).

Intel Arc or iGPU, with `docker run`. The container runs as your user, so it can write the
two folders it keeps. It joins the group that owns the GPU's render nodes (`/dev/dri/renderD*`,
the `render` group on most distributions, the same for every node). From a clone of the repo,
`scripts/audit_hardware.sh --env` writes that group to `.env` for you:

```bash
mkdir -p model_cache data
export ADMIN_API_KEY="$(openssl rand -hex 32)"   # keep it, the settings page asks for it
docker run -d --name holywhisper -p 9000:9000 --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --device /dev/dri:/dev/dri --group-add "$(stat -c '%g' /dev/dri/renderD* | head -1)" \
  -e ASR_ENGINE=INTEL-WHISPER -e INTEL_WORD_TIMESTAMPS=true -e ENABLE_VOCAL_SEPARATION=true \
  -v ./model_cache:/app/model_cache -v ./data:/app/data \
  ghcr.io/mandopatriot/holywhisper:intel
```

The same with Docker Compose:

```yaml
services:
  holywhisper:
    image: ghcr.io/mandopatriot/holywhisper:intel
    container_name: holywhisper
    user: "1000:1000" # your user (id -u, id -g), so it can write model_cache and data
    ports:
      - "9000:9000"
    devices:
      - /dev/dri:/dev/dri
    group_add:
      # In .env: echo "HOST_INTEL_RENDER_GID=$(stat -c '%g' /dev/dri/renderD* | head -1)" >> .env
      - "${HOST_INTEL_RENDER_GID:?set HOST_INTEL_RENDER_GID in .env}"
    environment:
      - HOME=/tmp
      - ASR_ENGINE=INTEL-WHISPER
      - INTEL_WORD_TIMESTAMPS=true
      - ENABLE_VOCAL_SEPARATION=true
      # In .env: echo "ADMIN_API_KEY=$(openssl rand -hex 32)" >> .env
      - ADMIN_API_KEY=${ADMIN_API_KEY:?set ADMIN_API_KEY in .env}
      - API_KEY=${API_KEY:-}  # see below before setting it
    volumes:
      - ./model_cache:/app/model_cache
      - ./data:/app/data
    restart: unless-stopped
```

`ADMIN_API_KEY` guards the settings, log and purge routes. `API_KEY` would also guard
transcription, but neither Bazarr's Whisper provider nor the Whisper Subtitles plugin can send a
key yet. So with either of them leave `API_KEY` empty and keep port 9000 on your own network,
never forwarded from the internet. OpenAI-style clients that send a key work with it set.

For the CPU, use the `cpu` tag and leave out `devices`, `group_add` and the `INTEL_` line. In
Bazarr, add the Whisper provider with the address `http://<host>:9000`. The status page is at
`http://<host>:9000`.

## Hardware

| Hardware | Tag | Transcription | Tested on HolyWhisper |
| --- | --- | --- | --- |
| Intel Arc GPU | `intel` | GPU (OpenVINO), large-v3-turbo | **Yes**, Arc A380 |
| Intel iGPU | `intel` | GPU (OpenVINO), large-v3-turbo | Not yet tested on HolyWhisper |
| Intel NPU | `intel` | CPU; the NPU runs vocal isolation | Not yet tested on HolyWhisper |
| No GPU | `cpu` | CPU, large-v3-turbo | **Yes** |
| NVIDIA GPU | `nvidia`; `nvidia-whisperx` for speaker labels | GPU (CUDA) | Not yet tested on HolyWhisper |
| NVIDIA GPU and Intel iGPU | `nvidia-intel` | either GPU | Not yet tested on HolyWhisper |
| AMD GPU | `cpu` | CPU | AMD GPUs aren't supported for now |

## Settings you'll likely change

| Setting | Default | What it does |
| --- | --- | --- |
| `ASR_ENGINE` | `AUTO` (faster-whisper) | `INTEL-WHISPER` to transcribe on an Intel GPU. |
| `ENABLE_VOCAL_SEPARATION` | `false` | Isolates the voices before decoding. About 0.1 s per second of audio extra, for more lines kept and fewer errors under music. |
| `CENTER_CHANNEL` | `true` | Decodes a 5.1, 7.1 or Atmos track from its centre channel, where films put the dialogue. It needs the source file, so in Bazarr turn on "Pass video filename to Whisper". Bazarr's default upload is already mixed down to mono, and stereo is never touched. |
| `INTEL_WORD_TIMESTAMPS` | `false` | Word timings on Intel. Needed for word-timed cues there. |
| `ASR_MODEL` | large-v3-turbo on an Intel GPU and the CPU; large-v3 on NVIDIA | Other Whisper weights. Turbo can't translate, so a `task=translate` request swaps to large-v3 for that request and back afterwards (`TRANSLATE_WITH_LARGE_V3`, on by default). |
| `API_KEY`, `ADMIN_API_KEY` | (empty) | Set both when the port is reachable from other machines. |
| `VAD_SPEECH_PAD_MS` | 400 ms (faster-whisper), 500 ms (Intel) | Silence kept around each stretch of speech. More keeps more short lines and costs time ([TUNING](docs/TUNING.md)). |

Every setting: [docs/SETTINGS.md](docs/SETTINGS.md) and [docs/REFERENCE.md](docs/REFERENCE.md#configuration-reference).

## How it compares

Against [subgen](https://github.com/McCloudS/subgen) 2026.12.7, the other self-hosted Whisper
server for Bazarr, on the same hardware with the same audio. Each run is scored against the
human subtitles of ten TV episodes and films, about 6.8 hours of audio. HolyWhisper runs its
defaults, with vocal isolation and word timing on for the A380 (on by default in the GPU
images from 2.0.0). subgen runs its own defaults with each of its two models. The method and every
per-title number are in [docs/COMPARISON.md](docs/COMPARISON.md).

On an Intel Arc A380 (subgen's `vulkan` image, whisper.cpp)

| | HolyWhisper | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Time for all ten | **55 min** | 80 min | 116 min |
| Words right | 82.1% | 82.8% | **83.3%** |
| Spoken lines kept | 91.0% | **91.9%** | **91.9%** |
| Sung lines kept | **173 of 254** | 148 | 172 |
| Made-up spoken lines over silence | **33** | 144 | 92 |
| Made-up sung lines over silence | **62** | 103 | 91 |
| Lines starting within 0.2 s of the human line | **54%** | 41% | 45% |
| Lines in all lowercase, run together | **4** | 273 | 219 |

On the CPU (four cores, five of the episodes, subgen's `cpu` image)

| | HolyWhisper | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Time for all five | **14 min** | 33 min | 56 min |
| Words right | 85.7% | **87.5%** | 87.2% |
| Spoken lines kept | 93.6% | 94.5% | **94.8%** |
| Made-up spoken lines over silence | **0** | 48 | 30 |
| Lines starting within 0.2 s of the human line | **53%** | 43% | 46% |

In short, HolyWhisper is much faster on both and puts far less text where nobody speaks.
Its timing is tighter and its lines read like subtitles. subgen gets slightly more words
right and keeps slightly more lines, most clearly on the CPU. There HolyWhisper drops more
quiet speech, and a setting that trades time for those lines is described in
[docs/TUNING.md](docs/TUNING.md#vad-filter).

One known limit is non-English speech that's quiet in the mix. On a Spanish film (Apocalypse Z)
HolyWhisper kept 59% of the spoken lines, and most of the rest were long stretches where the
speech detector heard silence. With the detector off those stretches came back, so the fix
belongs there, and one is planned.

## With the Whisper Subtitles plugin

The plugin syncs existing subtitles to the audio using HolyWhisper's word timings. It was given
the human subtitles of 42 films and episodes, as they are and with damage added. They were moved
later or earlier by 2.5 s and 1.2 s, moved by 0.6 s, retimed for the wrong frame rate, and given
two jumps partway through. Everything ran against HolyWhisper's defaults on the A380, with the
plugin's 2.0 development build (main at 9ba9915).

| | timed by words | timed by phrases |
| --- | --- | --- |
| Moved 2.5 s or 1.2 s, fixed | 73 of 84 | 76 of 84 |
| Moved 0.6 s, fixed | 32 of 42 | 1 of 42 |
| Wrong frame rate, fixed | 39 of 42 | 40 of 42 |
| Two jumps, fixed | 28 of 42 | 0 of 42 |
| Correct subtitle left alone | 34 of 42 | 42 of 42 |
| Made worse | 3 | 0 |

With word timings, 3 of the two-jump subtitles were only partly fixed (Edge of Tomorrow,
Whiplash and an X-Files episode). The plugin found the first jump, missed the second and synced
anyway, so about the last quarter of the lines ended up about 2 s early instead of 1.5 s late.

Word timing is what lets the plugin fix the small offsets and the jumps. Timing by phrases
never moves a subtitle for a jump. Most of the correct subtitles it moved are ones whose lines
appear well before the words are spoken. One, the Saving Private Ryan subtitle file, was really
0.96 s off against the subtitle embedded in the film, and the plugin brought it within 0.03 s.

## More

- [Reference](docs/REFERENCE.md): features, every setting, the full Compose file, the API, Bazarr setup.
- [Tuning](docs/TUNING.md): every default and the measurements behind it.
- [Setup](docs/SETUP.md): building images and running the validation checks.
- [API](docs/API.md) and [architecture](docs/ARCHITECTURE.md).
- [Security](SECURITY.md): reporting a vulnerability.
- [Contributing](.github/CONTRIBUTING.md): pull requests, the check suite and the licence for contributions.

## Credits and licence

HolyWhisper is licensed under the [GNU AGPL-3.0](LICENSE), © 2026 mandopatriot. It builds on
[Whisper Pro ASR](https://github.com/ventura8/Whisper-Pro-ASR) by Sergiu Alexandrescu, and the
code that comes from there stays under its [MIT licence](LICENSES/MIT-Whisper-Pro-ASR.txt). The
models it downloads have their own licences, listed with the details in [NOTICE.md](NOTICE.md).
