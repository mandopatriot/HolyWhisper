# Notice

## Licence

HolyWhisper as a whole is distributed under the GNU Affero General Public License, version 3 only (AGPL-3.0-only, [LICENSE](LICENSE)), © 2026 mandopatriot.

It builds on [Whisper Pro ASR](https://github.com/ventura8/Whisper-Pro-ASR), © 2026 Sergiu Alexandrescu. Code that comes from Whisper Pro ASR, whoever wrote it, stays under the MIT licence it was released with. The full text is in [LICENSES/MIT-Whisper-Pro-ASR.txt](LICENSES/MIT-Whisper-Pro-ASR.txt), and that code is also available under MIT from github.com/ventura8/Whisper-Pro-ASR. Changes and additions made in the mandopatriot/Whisper-Pro-ASR fork and in HolyWhisper are under AGPL-3.0. They were contributed by mandopatriot, apart from automated dependency updates from Dependabot and GitHub Actions. One commit there (505c667, by bsaurusrex) is a copy of Whisper Pro ASR commit e410a3f, so it's Whisper Pro ASR code and stays under MIT like the rest.

The running service offers its source to everyone who uses it, as AGPL-3.0 section 13 asks: the dashboard footer links to it, and `/` and `/status` return the link as `source`, naming the running commit when the image records one. A modified version run as a network service must offer its own source the same way, by setting `HOLYWHISPER_SOURCE_URL`.

HolyWhisper's history continues from Whisper Pro ASR commit 330e2d4 ("Merge pull request #68", 2026-12-14, the v1.6.2 line). In HolyWhisper's own history that commit is 7deea18, with the same tree. The git history shows which lines came from where.

## Container images

The images include Python packages and system libraries under their own licences. All of them can be distributed with AGPL-3.0 code, with these notes.

- **NVIDIA CUDA libraries.** The nvidia, nvidia-intel, nvidia-whisperx and full images include NVIDIA's CUDA libraries as Python wheels (cuBLAS, cuDNN and others). They're proprietary, redistributed under NVIDIA's licence terms, and not covered by AGPL-3.0. The cpu, intel and intel-xpu images don't include them.
- **diffq.** audio-separator depends on diffq (CC BY-NC 4.0) for its Demucs models. The images remove it, because HolyWhisper's vocal isolation uses MDX-Net, which doesn't need it, and every image build checks that.

## Downloaded models

HolyWhisper downloads its models at run time. None is part of this repository or of the container images. The table lists the defaults and the optional engines. A model named in `ASR_MODEL` is downloaded from the repository it names, under that repository's licence.

| Model | Used for | Source | Licence |
| --- | --- | --- | --- |
| Whisper large-v3 (CTranslate2) | Default on an NVIDIA GPU | [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT |
| Whisper large-v3-turbo (CTranslate2) | Default on the CPU | [dropbox-dash/faster-whisper-large-v3-turbo](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) (faster-whisper asks for mobiuslabsgmbh/faster-whisper-large-v3-turbo, which now redirects there) | MIT |
| Whisper large-v3-turbo (OpenVINO, fp16) | Default on an Intel GPU | [OpenVINO/whisper-large-v3-turbo-fp16-ov](https://huggingface.co/OpenVINO/whisper-large-v3-turbo-fp16-ov) | MIT |
| Whisper large-v3 (OpenVINO, fp16) | Intel, when large-v3 is chosen | [OpenVINO/whisper-large-v3-fp16-ov](https://huggingface.co/OpenVINO/whisper-large-v3-fp16-ov) | Apache-2.0 |
| Parakeet TDT 0.6B v3 and v2, Canary 1B v2 (ONNX) | The NeMo engine, when chosen | [istupakov](https://huggingface.co/istupakov)'s ONNX exports of NVIDIA's models | CC BY 4.0 |
| UVR-MDX-NET-Inst_HQ_3 | Vocal isolation | [TRvlvr/model_repo](https://github.com/TRvlvr/model_repo) release files | Not stated by the publisher |
| PANNs MobileNetV2, WeSpeaker ResNet34 | Sung lines | See the next section | CC BY 4.0 weights |
| wav2vec2 alignment models | WhisperX images, word alignment per language | Chosen by WhisperX | Each model's own licence |
| pyannote speaker-diarization-3.1 | WhisperX images, speaker diarization when requested | [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) (gated) | MIT |

## Sung-lines models in detail

Each download is pinned to one file by its sha256 (`modules/core/model_provisioning.py`), and a file that does not match is refused. The sung-lines models are downloaded at startup when every request would use them: the tagger under `SUNG_LINES=always`, and both under `auto` on a server with `ENABLE_VOCAL_SEPARATION=true`; otherwise each is downloaded by the first request that needs it, and `SUNG_LINES=never` downloads neither.

### Sung lines (`SUNG_LINES`)

| | Sound tagger | Voice model |
| --- | --- | --- |
| Model | PANNs MobileNetV2, trained on AudioSet | WeSpeaker ResNet34 (`voxceleb_resnet34_LM`), trained on VoxCeleb2 |
| Used for | Speech and Singing probabilities per second | A speaker embedding per segment, from the vocal stem |
| File | `MobileNetV2_mAP=0.383.pth` (20.8 MB) | `voxceleb_resnet34_LM.onnx` (26.5 MB) |
| Source | Zenodo record [3987831](https://zenodo.org/record/3987831), DOI 10.5281/zenodo.3987831 | [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) on Hugging Face, revision `f0c48c298fd835726c27956a5d617bad7115627e` |
| sha256 | `22437af9eb5ed1854b5ad285b4a17d5fc566f1a3b23df40db5541f5705ca340f` | `7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068` |
| Weights licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Code licence | MIT (github.com/qiuqiangkong/audioset_tagging_cnn), Copyright (c) 2018-2020 Qiuqiang Kong | Apache-2.0 (github.com/wenet-e2e/wespeaker) |
| Authors | Qiuqiang Kong, Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang, Mark D. Plumbley | The WeSpeaker authors (Hongji Wang, Chengdong Liang, Shuai Wang, Zhengyang Chen, Binbin Zhang, Xu Xiang, Yanlei Deng, Yanmin Qian) |
| Training data | [AudioSet](https://research.google.com/audioset/) (Google; labels and ontology under CC BY 4.0 and CC BY-SA 4.0) | [VoxCeleb](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/) (University of Oxford VGG; CC BY 4.0) |

What this project does with them:

- **PANNs MobileNetV2.** The weights are loaded unchanged, as tensors only. The network's forward pass is written out in numpy in `modules/inference/pipeline/sound_tagger.py`, following the model definition in the authors' MIT-licensed repository; no code is copied from it. `tests/fixtures/sung_models/tagger_reference.npz` holds the authors' PyTorch model's outputs for random (untrained) weights, as a test reference.
- **WeSpeaker ResNet34.** The ONNX file is run unchanged through ONNX Runtime. Its input features (Kaldi's log mel filterbank) are computed in numpy in `modules/inference/pipeline/voice_embedder.py`.

Please cite:

- Qiuqiang Kong, Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang, Mark D. Plumbley. "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition." IEEE/ACM Transactions on Audio, Speech, and Language Processing 28 (2020): 2880-2894.
- Hongji Wang, Chengdong Liang, Shuai Wang, Zhengyang Chen, Binbin Zhang, Xu Xiang, Yanlei Deng, Yanmin Qian. "Wespeaker: A Research and Production Oriented Speaker Embedding Learning Toolkit." ICASSP 2023.
- Jort F. Gemmeke et al. "Audio Set: An ontology and human-labeled dataset for audio events." ICASSP 2017.
- Arsha Nagrani, Joon Son Chung, Andrew Zisserman. "VoxCeleb: A large-scale speaker identification dataset." Interspeech 2017; Joon Son Chung, Arsha Nagrani, Andrew Zisserman. "VoxCeleb2: Deep Speaker Recognition." Interspeech 2018.
