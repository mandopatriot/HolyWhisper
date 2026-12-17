# Notice

HolyWhisper is © 2026 mandopatriot and builds on Whisper Pro ASR, © 2026 Sergiu Alexandrescu; both are MIT-licensed (see [LICENSE](LICENSE)).

## Third-party models

HolyWhisper downloads the models below at run time; none is part of this repository or of the container image. Each download is pinned to one file by its sha256 (`modules/core/model_provisioning.py`), and a file that does not match is refused. The sung-lines models are downloaded at startup when every request would use them: the tagger under `SUNG_LINES=always`, and both under `auto` on a server with `ENABLE_VOCAL_SEPARATION=true`; otherwise each is downloaded by the first request that needs it, and `SUNG_LINES=never` downloads neither.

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
