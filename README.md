# HolyWhisper

A self-hosted Whisper server that writes subtitles from a video's audio. It runs on CPU,
Intel GPU and NVIDIA GPU, with large-v3-turbo on the CPU and an Intel GPU and large-v3 on an
NVIDIA GPU.

It's built for [Bazarr](https://www.bazarr.media/)'s Whisper provider and for
[HolyArrs](https://github.com/HolyArrs/HolyArrs). HolyArrs uses HolyWhisper through the
[HolySubtitles](https://github.com/mandopatriot/HolySubtitles) plugin (formerly Whisper Subtitles).
HolyWhisper's name is a nod to HolyArrs, which it was built to pair with. It also speaks the OpenAI
`/v1/audio/transcriptions` API.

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
- **Fast on a small GPU.** On an Intel Arc A380 (6 GB), large-v3-turbo takes about 14 minutes for a
  two-hour film with vocal isolation, which the `intel` image has on by itself. Without it, it takes under
  four minutes, with the worker at about 2 GB.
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

**Keys.** Always set `ADMIN_API_KEY`. Without it and without `API_KEY`, any client on your network can get at
the settings, the logs and the task history with its live text. To see them on the dashboard, type the key
into its Settings. Without a key, a dashboard opened by a real domain name over plain http shows them only
with that name in [`TRUSTED_HOSTS`](docs/SETUP.md). `API_KEY` also guards transcription. Bazarr's
Whisper provider can't send a key yet, and the HolySubtitles plugin can from its version 2.2.0 on. So with
Bazarr leave `API_KEY` empty and keep port 9000 on your own network, never forwarded from the internet. OpenAI-style clients that
send a key work with it set.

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

Each tag above follows releases, so it moves to a new release's image when one comes out. `ghcr.io/mandopatriot/holywhisper:2.4.0-intel` and the like pin one release. `:latest` is the latest release's `full` image, with every engine in one and the largest download. Builds of `main` between releases are `main-intel` and the like.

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

## Settings to set

| Setting | Default | What it does |
| --- | --- | --- |
| `PUID`, `PGID` | `PUID`: `65534` (`nobody`). `PGID`: the same number as `PUID` | Your own user, from `id -u` and `id -g`. Never 0. Without `PUID`, the service runs as `nobody`. |
| `ADMIN_API_KEY` | (empty) | Guards the settings, the logs and the task history. Always set it. |
| `API_KEY` | (empty) | Guards transcription. Set it only when every client can send a key. Bazarr can't. The HolySubtitles plugin can, from 2.2.0 on. |

Everything else already has a good default for your image, so you can leave it alone. Every option is in
[docs/SETTINGS.md](docs/SETTINGS.md) and [docs/REFERENCE.md](docs/REFERENCE.md#configuration-reference).

### Worth trying on a slower card: faster vocal isolation

`UVR_PREPARE_AHEAD=true` lets the processor prepare the next piece of the vocal isolation while the graphics
card works on this one, so the card waits less. It's worth trying when vocal isolation runs on a slower card.
On an Arc A380 a film took 3 to 9% less time and an episode 5 to 15%. On an RTX 5080 it made no real difference.
The voice is the same with and without it.
It does nothing when the isolation runs on the processor, as with the `cpu` image.

It's off by default. Put `- UVR_PREPARE_AHEAD=true` under `environment:` in the Compose file above, or
`-e UVR_PREPARE_AHEAD=true` into `docker run`. With this repository's own `docker-compose.yml`, the line
`UVR_PREPARE_AHEAD=true` in `.env` is enough.

It takes up to 254 MB more memory and gives the processor more work. If your films take longer with it, on a
weak processor or with little memory, take it out again. The measurements are in
[docs/TUNING.md](docs/TUNING.md#faster-vocal-isolation-uvr_prepare_ahead).

## How it compares

[subgen](https://github.com/McCloudS/subgen) is another self-hosted Whisper server that works with
Bazarr. Both programs got the same audio on the same hardware, and their subtitles were compared with
the ones people made for the same ten TV episodes and films (6.85 hours). People shorten speech when
they write subtitles, so no program gets near 100%. Songs aren't counted here. HolyWhisper ran as it comes.
For subgen we set the models, because its own default is medium. On the processor medium ran too.

On an Intel Arc A380 (HolyWhisper 2.1.0 and subgen 2026.12.7 with `large-v3-turbo-q5_0` and `large-v3`)

| | HolyWhisper | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Time for all ten (lower is better) | **47 min** | 80 min | 116 min |
| Words right (higher is better) | 84.8% | 85.9% | **86.0%** |
| Spoken lines kept (higher is better) | 91.3% | **91.8%** | **91.8%** |
| Made-up lines where nobody speaks (lower is better) | **26** | 88 | 64 |
| Lines shown over 5 s too early (lower is better) | **4** | 84 | 48 |
| Lines starting within 0.2 s of the human line (higher is better) | **54%** | 41% | 45% |
| Lines in all lowercase, run together (lower is better) | **0** | 268 | 214 |

On a processor (four cores, five of the episodes, HolyWhisper 2.1.0 and subgen 2026.12.19 with
`medium-q8_0`, `large-v3-turbo-q8_0` and `large-v3`)

| | HolyWhisper | subgen, medium (its default) | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- | --- |
| Time for all five (lower is better) | **13 min** | 37 min | 35 min | 68 min |
| Words right (higher is better) | 86.6% | 87.9% | **89.1%** | 88.7% |
| Spoken lines kept (higher is better) | 93.8% | **95.2%** | 94.9% | 94.8% |
| Made-up lines where nobody speaks (lower is better) | **1** | 3 | 28 | 22 |
| Lines shown over 5 s too early (lower is better) | **4** | 12 | 19 | 22 |
| Lines starting within 0.2 s of the human line (higher is better) | **58%** | 47% | 43% | 46% |
| Lines in all lowercase, run together (lower is better) | 81 | **11** | 70 | 97 |

HolyWhisper is faster on both, its lines start closer to the speech, and fewer of them come early or where
nobody speaks. subgen gets slightly more words right and keeps slightly more of the spoken lines. If you
change nothing on a processor, HolyWhisper takes about a third of subgen's time, and subgen's medium
writes far fewer lines in lowercase.

HolyWhisper was also tuned on these titles and subgen wasn't, so read its numbers as a good case. The two
haven't been compared on an NVIDIA card yet. The method, the songs and every title are in
[docs/COMPARISON.md](docs/COMPARISON.md).

A known limit of HolyWhisper is its speech detector, which can take very quiet dialogue or a shouted
scene for noise and leave it out. [What was measured](docs/COMPARISON.md#a-known-limit) is in the
comparison, and a better way is planned
([#136](https://github.com/mandopatriot/HolyWhisper/issues/136)).

## With the HolySubtitles plugin

[HolySubtitles](https://github.com/mandopatriot/HolySubtitles) is an optional plugin for
[HolyArrs](https://github.com/HolyArrs/HolyArrs), a media manager. You don't need either of them to use
HolyWhisper, and Bazarr works without them.

The plugin has HolyWhisper write subtitles for your films and episodes. It can also repair the timing of
subtitles you already have, by comparing them with what is said. HolyWhisper sends a time for every
word, and that's what lets the plugin fix small shifts and jumps.

To test the repair, the real subtitles of 40 films and episodes were damaged on purpose, and the plugin
(2.1.4) had to put them right, once with HolyWhisper and once with subgen. Fixed means that the lines are
back within 0.3 s of where they were. In brackets: within 0.5 s.

| | HolyWhisper | subgen |
| --- | --- | --- |
| Moved 2.5 s later or 1.2 s earlier, fixed (higher is better) | 58 (66) of 80 | 52 (61) of 80 |
| Moved 0.6 s later, fixed (higher is better) | 29 (29) of 40 | 23 (26) of 40 |
| Wrong frame rate, fixed (higher is better) | 30 (33) of 40 | 26 (31) of 40 |
| Two jumps, fixed (higher is better) | 17 (21) of 38 | 0 of 38 |
| Correct subtitle left alone (higher is better) | 40 of 40 | 39 of 40 |
| Made worse (lower is better) | 0 | 1 |

- **Two jumps:** the plugin repairs jumps only with the time of every word. subgen's answers have times for
  whole phrases, so the plugin leaves such a subtitle alone.
- **Moved 0.6 s:** with HolyWhisper 6 and with subgen 8 of these were left alone because they still fit well
  enough for the plugin's own limits.
- **Made worse:** with subgen, one correct subtitle of an episode was moved by 0.65 s.
- When the pieces of a film don't agree clearly enough, the plugin leaves the subtitle as it is.
- One more subtitle isn't counted: its own times are about 0.9 s off, so there is nothing to measure from.
- Two subtitles are missing from the row of two jumps, for both. With HolyWhisper the plugin wanted to
  listen in one more place and found none left there. It left both alone. With subgen it left them alone too.

Both used the turbo model in the same size: HolyWhisper (2.1.0, some answers from the 2.0.1 candidate) on an
Intel Arc A380, subgen 2026.12.19 on a processor, where its own default is medium. So this compares the
timing, not the speed. The plugin was tuned with HolyWhisper on many of these titles and not with subgen, so
read HolyWhisper's column as a good case. More about this test is in
[docs/COMPARISON.md](docs/COMPARISON.md#the-holysubtitles-plugins-sync-test).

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
