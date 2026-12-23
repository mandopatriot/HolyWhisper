# HolyWhisper

A self-hosted Whisper server that writes subtitles from a video's audio. It runs on CPU,
Intel GPU and NVIDIA GPU, with large-v3-turbo on the CPU and an Intel GPU and large-v3 on an
NVIDIA GPU.

It's built for [Bazarr](https://www.bazarr.media/)'s Whisper provider and for
[HolyArrs](https://github.com/HolyArrs/HolyArrs). HolyArrs uses HolyWhisper through the
[Whisper Subtitles](https://github.com/mandopatriot/whisper-subtitles) plugin, so you need both.
The name is a nod to HolyArrs, which HolyWhisper was built to pair with. It also speaks the
OpenAI `/v1/audio/transcriptions` API.

HolyWhisper builds on [Whisper Pro ASR](https://github.com/ventura8/Whisper-Pro-ASR) by
Sergiu Alexandrescu, and the full history of both is kept here.

<p>
<a href="docs/assets/dashboard-active.png"><img src="docs/assets/dashboard-active.png" width="32%" alt="The dashboard with a film being transcribed: its progress, its speed, the time left and the graphics card it runs on"></a>
<a href="docs/assets/dashboard-history.png"><img src="docs/assets/dashboard-history.png" width="32%" alt="The history: finished jobs with their length, the time they took and their subtitles to download"></a>
<a href="docs/assets/dashboard-charts.png"><img src="docs/assets/dashboard-charts.png" width="32%" alt="The charts: the processor's load over the last ten minutes"></a>
</p>

A running job, the history and the charts. Click one to see it full size.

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
  traffic is the model download on first start. There is no crash reporting or telemetry, and
  [docs/PRIVACY.md](docs/PRIVACY.md) lists every outside request.

## Quick start

The image is `ghcr.io/mandopatriot/holywhisper`. Container image names must be lowercase, so
it's `holywhisper` there, though the project is HolyWhisper. Pick the tag for your hardware
from the [table below](#hardware). Models download on first start into `./model_cache` (about
1.7 GB, or 3.2 GB for an NVIDIA GPU).

Intel Arc or iGPU, with `docker run`. `PUID` and `PGID` are your user (`id -u`, `id -g`, never 0): the
container gives its two folders to that user, joins the groups of the GPU's device nodes
(`/dev/dri/renderD*`) by itself, and then runs the service as that user with no root powers left:

```bash
mkdir -p model_cache data
export ADMIN_API_KEY="$(openssl rand -hex 32)"; echo "$ADMIN_API_KEY"   # keep it, the dashboard asks for it
docker run -d --name holywhisper --restart unless-stopped -p 9000:9000 -e PUID="$(id -u)" -e PGID="$(id -g)" \
  -e ADMIN_API_KEY="${ADMIN_API_KEY:?set it first}" \
  --device /dev/dri:/dev/dri \
  -v ./model_cache:/app/model_cache -v ./data:/app/data \
  --tmpfs /tmp/whisper:size=2G,mode=1777 \
  ghcr.io/mandopatriot/holywhisper:intel
```

The same with Docker Compose:

```yaml
services:
  holywhisper:
    image: ghcr.io/mandopatriot/holywhisper:intel
    container_name: holywhisper
    ports:
      - "9000:9000"
    devices:
      - /dev/dri:/dev/dri
    environment:
      - PUID=1000 # your user (id -u, id -g): it owns model_cache and data, and the service runs as it
      - PGID=1000
      # In .env: echo "ADMIN_API_KEY=$(openssl rand -hex 32)" >> .env
      - ADMIN_API_KEY=${ADMIN_API_KEY:?set ADMIN_API_KEY in .env}
      - API_KEY=${API_KEY:-}  # see below before setting it
    volumes:
      - ./model_cache:/app/model_cache
      - ./data:/app/data
    tmpfs:
      - /tmp/whisper:size=2G,mode=1777 # temp files in RAM; sizing in docs/TUNING.md
    restart: unless-stopped
```

**NVIDIA GPU.** Install the NVIDIA Container Toolkit and driver 580 or newer on the host, and use the
`nvidia` tag. In `docker run`, put `--gpus all` in place of `--device /dev/dri:/dev/dri`. In Compose,
put this in place of the `devices:` block:

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

**No GPU.** Use the `cpu` tag and leave out the `--device` line or the `devices:` block. Vocal
isolation is off there, and `ENABLE_VOCAL_SEPARATION=true` turns it on.

**Unraid.** Don't run the command above in its terminal, where you're root.
[These fields](docs/SETUP.md#unraid) go into **Add Container**.

The dashboard is at `http://<server's IP>:9000`.

**Keys.** Always set `ADMIN_API_KEY`. Without it, any client on your network can get at the settings, the
logs and the task history with its live text. To see them on the dashboard, type the key into its
Settings. `API_KEY` would also guard transcription, but neither Bazarr's Whisper provider nor the Whisper
Subtitles plugin can send a key yet. So with either of them leave `API_KEY` empty and keep port 9000 on
your own network, never forwarded from the internet. OpenAI-style clients that send a key work with it set.

### Connect Bazarr

1. Under **Settings > Providers**, add **Whisper** with the endpoint `http://<server's IP>:9000`.
   `127.0.0.1` usually doesn't work when Bazarr runs in a container.
2. **Don't skip this one:** set **Transcription/translation timeout in seconds** to `54000` (15 hours).
   Bazarr's default is one hour, and the time in the queue counts. A film that takes longer is started three
   times and never answered, and the next search does the same again.
   **Test Connection** then shows HolyWhisper's version.
3. A Whisper subtitle's score is below Bazarr's default minimum, so Bazarr never fetches one by itself.
   Under **Settings > Subtitles**, on the **Processing** tab, open **Whisper As Fallback** and turn on
   **Use Whisper as Fallback for Automated Searches** (Bazarr 1.6 and newer). Single series and new imports
   have switches of their own there. Or
   [lower the minimum scores](https://wiki.bazarr.media/Additional-Configuration/Whisper-Provider/).
4. To try it, search manually for an episode's subtitles and pick the Whisper one. The job shows on
   the dashboard, `http://<server's IP>:9000`, and waits there while the models download.

[Setup](docs/SETUP.md#check-that-it-works) has the checks for your GPU and the usual first errors.

## Hardware

| Hardware | Tag | Transcription | Tested on HolyWhisper |
| --- | --- | --- | --- |
| Intel Arc GPU | `intel` | GPU (OpenVINO), large-v3-turbo | **Yes**, Arc A380 |
| Intel iGPU, 11th-generation Core, N100 or newer | `intel` | GPU (OpenVINO), large-v3-turbo | Not yet tested on HolyWhisper ([check yours](docs/SETUP.md#check-that-the-intel-gpu-is-used)) |
| Older Intel iGPU, such as the UHD 630 | `cpu` | CPU | The `intel` image's driver doesn't support it |
| Intel NPU | `intel` | CPU; the NPU runs vocal isolation | Not yet tested on HolyWhisper |
| No GPU | `cpu` | CPU, large-v3-turbo | **Yes** |
| NVIDIA GPU, GTX 16, RTX 20 or newer ([older ones](docs/REFERENCE.md#prerequisites)) | `nvidia` | GPU (CUDA), large-v3 | **Yes**, RTX 5080 |
| NVIDIA GPU and Intel iGPU | `nvidia-intel` | either GPU | Not yet tested on HolyWhisper. Its CUDA part is built like the one in `nvidia` |
| AMD GPU | `cpu` | CPU | AMD GPUs aren't supported for now |

Each tag above follows releases, so it moves to a new release's image when one comes out. `ghcr.io/mandopatriot/holywhisper:2.1.0-intel` and the like pin one release. `:latest` is the latest release's `full` image, with every engine in one and the largest download. Builds of `main` between releases are `main-intel` and the like.

## Check that an image is genuine

Releases from 2.2.0 on are signed. The signature shows that an image came from this repository's release workflow and hasn't been changed since. The signed SBOM lists every package in it, so you can look up whether a new vulnerability affects you.

Check a tag before you run it, with nothing to install:

```bash
docker run --rm ghcr.io/sigstore/cosign/cosign:v3.1.7 verify ghcr.io/mandopatriot/holywhisper:intel \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity-regexp '^https://github\.com/mandopatriot/HolyWhisper/\.github/workflows/ci\.yml@refs/tags/v'
```

It prints "The cosign claims were validated" and the image's digest, or an error if the image isn't signed by that workflow. For a `main-intel` build, end the pattern with `@refs/heads/main$` instead.

For the package list, use `verify-attestation --type spdxjson` in place of `verify` with the same options, and add this to the end: `| head -n 1 | jq -r .payload | base64 -d | jq .predicate > sbom.json`. The build record (commit, workflow run and base images) is part of the signed image:

```bash
docker buildx imagetools inspect ghcr.io/mandopatriot/holywhisper:intel --format '{{json .Provenance.SLSA}}'
```

## Settings you'll likely change

| Setting | Default | What it does |
| --- | --- | --- |
| `ASR_ENGINE` | `INTEL-WHISPER` in the `intel` image, `AUTO` (faster-whisper) in the others | The ASR engine. |
| `ENABLE_VOCAL_SEPARATION` | `true` in the GPU images, `false` in `cpu` | Isolates the voices before decoding. About 0.1 s per second of audio extra, for more lines kept and fewer errors under music. |
| `CENTER_CHANNEL` | `true` | Decodes a 5.1, 7.1 or Atmos track from its centre channel, where films put the dialogue. It needs the source file, so [share your media folders](docs/REFERENCE.md#-bazarr-configuration) with it. Bazarr's default upload is already mixed down to mono, and stereo is never touched. |
| `INTEL_WORD_TIMESTAMPS` | `true` in the `intel` image | Word timings on Intel. Needed for word-timed cues there. |
| `ASR_MODEL` | large-v3-turbo on the CPU and an Intel GPU, large-v3 on an NVIDIA GPU | Other Whisper weights. Turbo can't translate, so a `task=translate` request swaps to large-v3 for that request and back afterwards (`TRANSLATE_WITH_LARGE_V3`, on by default). |
| `API_KEY`, `ADMIN_API_KEY` | (empty) | `ADMIN_API_KEY`: always set it. `API_KEY`: set it only when every client can send a key. Bazarr and the Whisper Subtitles plugin can't. |
| `VAD_SPEECH_PAD_MS` | 400 ms (faster-whisper), 500 ms (Intel) | Silence kept around each stretch of speech. More keeps more short lines and costs time ([TUNING](docs/TUNING.md)). |

Every setting: [docs/SETTINGS.md](docs/SETTINGS.md) and [docs/REFERENCE.md](docs/REFERENCE.md#configuration-reference).

## How it compares

Against [subgen](https://github.com/McCloudS/subgen) 2026.12.7, another self-hosted Whisper
server for Bazarr, on the same hardware with the same audio. Each run is scored against the
human subtitles of ten TV episodes and films, about 6.8 hours of audio. HolyWhisper runs its
defaults, with vocal isolation and word timing on for the A380 (on by default in the GPU
images from 2.0.0). subgen runs its own defaults with each of its two models. The method and every
per-title number are in [docs/COMPARISON.md](docs/COMPARISON.md).

On an Intel Arc A380 (subgen's `vulkan` image, whisper.cpp)

| | HolyWhisper | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Time for all ten (lower is better) | **55 min** | 80 min | 116 min |
| Words right (higher is better) | 82.1% | 82.8% | **83.3%** |
| Spoken lines kept (higher is better) | 91.0% | **91.9%** | **91.9%** |
| Sung lines kept (higher is better) | **173 of 254** | 148 | 172 |
| Made-up spoken lines over silence (lower is better) | **33** | 144 | 92 |
| Made-up sung lines over silence (lower is better) | **62** | 103 | 91 |
| Lines starting within 0.2 s of the human line (higher is better) | **54%** | 41% | 45% |
| Lines in all lowercase, run together (lower is better) | **4** | 273 | 219 |

On the CPU (four cores, five of the episodes, subgen's `cpu` image)

| | HolyWhisper | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Time for all five (lower is better) | **14 min** | 33 min | 56 min |
| Words right (higher is better) | 85.7% | **87.5%** | 87.2% |
| Spoken lines kept (higher is better) | 93.6% | 94.5% | **94.8%** |
| Made-up spoken lines over silence (lower is better) | **0** | 48 | 30 |
| Lines starting within 0.2 s of the human line (higher is better) | **53%** | 43% | 46% |

In short, HolyWhisper is much faster on both and puts far less text where nobody speaks.
Its timing is tighter and its lines read like subtitles. subgen gets slightly more words
right and keeps slightly more lines, most clearly on the CPU. There HolyWhisper drops more
quiet speech, and a setting that trades time for those lines is described in
[docs/TUNING.md](docs/TUNING.md#vad-filter).

One known limit is the speech detector dropping real dialogue. On a Spanish film (Apocalypse Z)
HolyWhisper kept 59% of the spoken lines, and most of the rest were long quiet stretches where the
speech detector heard silence. Loud scenes can go too. In 10 Cloverfield Lane a shouted argument
of about 35 lines came out as 7. `SUNG_LINES_RECOVER_SPEECH=0.3` brings most of them back by decoding
the stretches the sound tagger hears as speech. It's off by default because on an Intel GPU it also
puts more made-up text over silence and starts some lines over 5 s early. A narrower version was tried
on three new films and didn't hold up on one of them ([#136](https://github.com/mandopatriot/HolyWhisper/issues/136)).

## With the Whisper Subtitles plugin

[Whisper Subtitles](https://github.com/mandopatriot/whisper-subtitles) is the plugin
[HolyArrs](https://github.com/HolyArrs/HolyArrs) uses to talk to HolyWhisper, so you need both.
It can write subtitles from scratch, and it can sync subtitles you already have to the audio.
The numbers below are for syncing.

The plugin was given the real subtitles of 42 films and episodes, once as released and once
with damage added on purpose. The damage was a move 2.5 s later or 1.2 s earlier, a move 0.6 s
later, a wrong frame rate, and two jumps partway through. A damaged subtitle counts as
fixed when its lines are back within 0.3 s of the speech. "Left alone" means the plugin rightly
made no change to a subtitle that was already right, and "made worse" means it moved a subtitle
and left its lines further from the speech than before. Timing by words uses HolyWhisper's word
timings, and timing by phrases uses only where each spoken phrase starts and ends.

Whisper Subtitles 2.0.0, against HolyWhisper's defaults on an Intel Arc A380

| | timed by words | timed by phrases |
| --- | --- | --- |
| Moved 2.5 s later or 1.2 s earlier, fixed (higher is better) | 74 of 84 | 78 of 84 |
| Moved 0.6 s later, fixed (higher is better) | 31 of 42 | 1 of 42 |
| Wrong frame rate, fixed (higher is better) | 38 of 42 | 37 of 42 |
| Two jumps, fixed (higher is better) | 24 of 42 | 0 of 42 |
| Correct subtitle left alone (higher is better) | 41 of 42 | 42 of 42 |
| Made worse (lower is better) | 0 | 0 |

Word timing is what lets the plugin fix the small shifts and the jumps. Timing by phrases
doesn't move a subtitle by less than 1 s, by design, and it can't see a jump. Timing by words
left 41 of the 42 as-released subtitles alone. The one it moved, the Saving Private Ryan
subtitle file, turned out to be about 0.9 s off, so moving it was right.

No subtitle was made worse in this run. In the earlier 1.7 runs, three subtitles with two jumps
(Edge of Tomorrow, Whiplash and an X-Files episode) were only partly fixed and ended up worse.
2.0 refuses a sync like that instead. Replaying those runs' HolyWhisper responses through 2.0
left all three alone and changed nothing else, but they didn't come up in this run under either
version, so the evidence for that change is the replay. Whisper's answers also vary a little
from run to run, and that accounts for most of the other differences from the 1.7 numbers.

Three Japanese and Korean titles were scored separately and aren't in the table. None
of them was made worse either. The numbers were measured on whisper-subtitles 7a55e6d, four
commits before the 2.0.0 tag, and the release adds no change to sync or to the written
subtitles.

## More

- [Setup](docs/SETUP.md): every `docker run` command, first checks and errors, building images, validation.
- [Reference](docs/REFERENCE.md): features, every setting, the full Compose file, the API, media folders for Bazarr.
- [Tuning](docs/TUNING.md): every default and the measurements behind it.
- [API](docs/API.md) and [architecture](docs/ARCHITECTURE.md).
- [Security](.github/SECURITY.md): reporting a vulnerability.
- [Contributing](.github/CONTRIBUTING.md): pull requests, the check suite and the licence for contributions.

## Credits and licence

HolyWhisper is licensed under the [GNU AGPL-3.0](LICENSE), © 2026 mandopatriot. It builds on
[Whisper Pro ASR](https://github.com/ventura8/Whisper-Pro-ASR) by Sergiu Alexandrescu, and the
code that comes from there stays under its [MIT licence](LICENSES/MIT-Whisper-Pro-ASR.txt). The
models it downloads have their own licences, listed with the details in [NOTICE.md](NOTICE.md).
