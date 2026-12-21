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

With every model in the cache, nothing is downloaded. Libraries that load a model by its Hugging Face id (Faster-Whisper's weights, pyannote's diarization pipeline) can still ask huggingface.co whether the cached copy is current, unless `HF_HUB_OFFLINE=1` is set. That request names the model and sends no audio or results.

## Library usage reports

Three libraries in the images reported usage by default. None of them does now.

- **OpenVINO**, in every image. Each `import openvino` sent a Google Analytics event through the openvino-telemetry package. The images no longer ship that package, and OpenVINO then uses a built-in stub that sends nothing. A build check fails if it comes back.
- **pyannote.audio**, in the nvidia-whisperx and full images. It sent usage reports to otel.pyannote.ai for model and pipeline loads and diarization runs. The images set `PYANNOTE_METRICS_ENABLED=0`.
- **huggingface_hub**, in every image. Its downloads added library and environment details to the request, and fetched a list of AI agent tools from huggingface.co/api/agent-harnesses. The images set `HF_HUB_DISABLE_TELEMETRY=1`, and a model download then makes only the download requests. huggingface_hub also checks for AI agent tools outside that setting, when it decides how to format terminal output. HolyWhisper doesn't use its command line or terminal output, and no such request showed up in testing, but that path isn't covered by the setting.

Setting `PYANNOTE_METRICS_ENABLED` or `HF_HUB_DISABLE_TELEMETRY` to another value in your own compose file turns that library's reports back on.

## The dashboard

The dashboard, the analytics page and `/docs` load everything from the server itself. Their fonts, charts library and Swagger UI ship in the image, and `static/vendor/README.md` lists them with their licences.

## Removed in 2.0.1

Earlier builds could send crash reports and usage events to a Sentry project when `SENTRY_DSN` was set. That code is gone. The `SENTRY_*` settings do nothing now, and `POST /system/client-error` no longer exists.
