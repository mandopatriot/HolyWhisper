# Reference outputs for the SUNG_LINES parity tests

Made on 2026-12-13 from the seeded inputs in `tests/inference/pipeline/sung_reference.py`. The original libraries are not test dependencies, so the outputs are committed.

## `tagger_reference.npz`

The PyTorch PANNs MobileNetV2 on `tagger_clips()`, loaded with `tagger_weights()` (random, untrained).

| | |
| --- | --- |
| Model definition | `pytorch/models.py` of github.com/qiuqiangkong/audioset_tagging_cnn at commit `542c8c8bbb4287de5b2b622bc502423b27474b33` |
| Libraries | torch 2.13.0+cpu, torchlibrosa 0.1.0 (the model's STFT and mel front end) |
| `probabilities` | `(3, 527)` float32: `model(clips)["clipwise_output"]` in eval mode |
| `logmel` | `model.logmel_extractor(model.spectrogram_extractor(clips))[:, 0, ::20, ::8]`: every 20th frame and 8th mel bin, in dB |

```python
model = MobileNetV2(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527)
weights = sung_reference.tagger_weights()
result = model.load_state_dict({name: torch.from_numpy(value) for name, value in weights.items()}, strict=False)
# The only keys left at their defaults: the model's own STFT kernels and the batch-norm counters.
assert not result.unexpected_keys
assert all(key.startswith("spectrogram_extractor") or key.endswith("num_batches_tracked") for key in result.missing_keys)
model.eval()
clips = torch.from_numpy(sung_reference.tagger_clips())
with torch.no_grad():
    probabilities = model(clips)["clipwise_output"].numpy()
    logmel = model.logmel_extractor(model.spectrogram_extractor(clips))[:, 0].numpy()
np.savez_compressed("tagger_reference.npz", probabilities=probabilities.astype(np.float32), logmel=logmel[:, ::20, ::8].astype(np.float32))
```

## `fbank_reference.npz`

kaldi-native-fbank 1.23.3 on `voice_wave()`: `fbank` is `(98, 80)` float32.

```python
options = kaldi_native_fbank.FbankOptions()
options.frame_opts.samp_freq = 16000
options.frame_opts.dither = 0.0
options.mel_opts.num_bins = 80
fbank = kaldi_native_fbank.OnlineFbank(options)
fbank.accept_waveform(16000, (sung_reference.voice_wave() * 32768.0).tolist())
fbank.input_finished()
reference = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)]).astype(np.float32)
np.savez_compressed("fbank_reference.npz", fbank=reference)
```

With the real checkpoint and real audio, the numpy tagger matched the PyTorch model to 1e-6 on all 527 outputs (64 two-second windows of Bubble Guppies S01E01).
