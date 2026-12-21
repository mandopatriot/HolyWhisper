# What leaves the machine

HolyWhisper has no crash reporting, analytics or telemetry of its own. Audio, transcripts, file names and logs stay on the server. Logs go to the container's output and to the log directory, and nowhere else.

## Model downloads

The server makes outside requests only to fetch model weights it doesn't have yet. That happens on first start and again only if a cached model is missing or fails its check. Each request is a plain download from a public host, and nothing about your audio or requests goes with it.

| Host | What it fetches |
| --- | --- |
| huggingface.co | The Whisper weights, Parakeet and the speaker models |
| github.com | The vocal isolation (UVR) models |
| zenodo.org | The sound tagger's weights |

With every model in the cache, the server makes no outside requests at all.

## The dashboard

The dashboard and analytics pages load their fonts from Google Fonts and their charts library from cdn.jsdelivr.net. Those requests come from the viewer's browser, not from the server.

## Removed in 2.0.1

Earlier builds could send crash reports and usage events to a Sentry project when `SENTRY_DSN` was set. That code is gone. The `SENTRY_*` settings do nothing now, and `POST /system/client-error` no longer exists.
