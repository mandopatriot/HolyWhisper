# What leaves the machine

HolyWhisper has no crash reporting, analytics or telemetry of its own. Audio, transcripts, file names and logs stay on the server. Logs go to the container's output and to the log directory, and nowhere else.

## Model downloads

The server makes outside requests to fetch model weights it doesn't have yet. That happens on first start, and again only if a cached model is missing or fails its check. Each request is a plain download from a public host, and nothing about your audio or requests goes with it.

| Host | What it fetches | Images |
| --- | --- | --- |
| huggingface.co | The Whisper weights (CTranslate2 and OpenVINO), Parakeet and Canary, and the speaker model | all |
| huggingface.co | WhisperX's alignment models for languages other than the five below, and pyannote's diarization pipeline | nvidia-whisperx, full |
| download.pytorch.org | WhisperX's alignment models for English, French, German, Spanish and Italian | nvidia-whisperx, full |
| github.com, raw.githubusercontent.com | The vocal isolation (UVR) models, and audio-separator's model list | all |
| zenodo.org | The sound tagger's weights | all |
| openaipublic.azureedge.net | The OpenAI Whisper weights, only with `ASR_ENGINE=OPENAI-WHISPER` | all |

Downloads from huggingface.co and github.com can be redirected to those sites' own file hosts.

With every model in the cache, the server makes no model requests at all.

## Library usage reports

The nvidia-whisperx and full images include pyannote.audio, which sends usage reports to otel.pyannote.ai by default. Each report covers a model or pipeline load, or the length of a file diarization ran on, with the number of speakers. It doesn't include audio, text or file names. Setting `PYANNOTE_METRICS_ENABLED=0` turns it off.

## The dashboard

The dashboard and analytics pages load their fonts from Google Fonts and their charts library from cdn.jsdelivr.net. Those requests come from the viewer's browser, not from the server.

## Removed in 2.0.1

Earlier builds could send crash reports and usage events to a Sentry project when `SENTRY_DSN` was set. That code is gone. The `SENTRY_*` settings do nothing now, and `POST /system/client-error` no longer exists.
