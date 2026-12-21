# Base images

Everything HolyWhisper's images get from apt, or compile from source, is built once a week into
prebuilt base images. This is so a normal image build fetches no Ubuntu packages. A slow or
failing `snapshot.ubuntu.com` then can't fail a pull request, and each build skips the apt
downloads and the FFmpeg compile.

## The images

These are build inputs for HolyWhisper's own images, not images to run. Use `ghcr.io/mandopatriot/holywhisper`.

`ghcr.io/mandopatriot/holywhisper-base`, built from `docker/base.Dockerfile`:

| tag | built from | adds | used by |
| --- | --- | --- | --- |
| `ubuntu-<snapshot>` | `ubuntu:24.04` | snapshot pin, runtime packages, `/opt/venv` | cpu |
| `ubuntu-cuda-<snapshot>` | the line above | CUDA runtime libraries | nvidia, nvidia-whisperx |
| `openvino-2026.5.1-<snapshot>` | `openvino/ubuntu24_runtime:2026.5.1` | snapshot pin, runtime packages, Intel GPU and NPU runtime | intel, intel-xpu |
| `openvino-2026.5.1-cuda-<snapshot>` | the line above | CUDA runtime libraries | nvidia-intel, full |
| `ffmpeg-9.0.3-<snapshot>` | FFmpeg's signed release tarball | `/usr/local` FFmpeg binaries, libraries and headers | all |

- `<snapshot>` is the build day, like `20261220T000000Z`. Normally that's also the `snapshot.ubuntu.com` date the packages came from. An image built by the archive fallback (below) carries the same day in its tag, but its packages are the live archive's.
- Each flavour also has a `<flavour>-latest` tag that moves with each build.
- Labels on every image:

  - `holywhisper.apt-source`: `snapshot`, or `archive` when the fallback below was used;
  - `holywhisper.snapshot`: the snapshot date, empty on an `archive` image.

## When they're built

`.github/workflows/base-images.yml` builds every flavour:

- on Sundays at 03:00 UTC;
- when run by hand;
- on a push to `main` that changes `docker/base.Dockerfile`, the install scripts it uses, or the workflow itself.

Packages come from that day's snapshot. A pull request that changes one of those files builds every flavour without pushing, in a job with read-only permissions, and that build is its test.

If a flavour's build still fails after apt's retries (`snapshot.ubuntu.com` answering 5xx for a
long stretch), the job rebuilds it from the live Ubuntu archive. It then marks the run with a
warning and labels the image `holywhisper.apt-source=archive`. Only the base build falls back. A
normal image build never fetches Ubuntu packages.

## Building one locally

```bash
docker buildx build -f docker/base.Dockerfile --target os \
  --build-arg UBUNTU_SNAPSHOT=20261217T000000Z -t holywhisper-base:ubuntu-local .
```

For the other flavours, use `--target os-cuda`, `os-intel`, `os-intel-cuda` or `ffmpeg`. The two
`os-intel` targets also need
`--build-arg RUNTIME_BASE=openvino-runtime`, the stage that pins the OpenVINO runtime image. Without `UBUNTU_SNAPSHOT`, the build uses the snapshot date pinned in the Dockerfile.
