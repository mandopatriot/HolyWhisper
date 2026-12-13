"""Seeded inputs for the SUNG_LINES model parity tests; tests/fixtures/sung_models/README.md says how the references were made.

tests/fixtures/sung_models/ holds what the original implementations return for these inputs:
- ``tagger_reference.npz``: the PyTorch PANNs MobileNetV2 (qiuqiangkong/audioset_tagging_cnn,
  torchlibrosa front end) loaded with :func:`tagger_weights`, on :func:`tagger_clips`;
- ``fbank_reference.npz``: kaldi-native-fbank (25 ms / 10 ms, no dither, 80 bins) on :func:`voice_wave`.

The weights are random, not trained: the test is of the arithmetic, layer for layer, and
needs no download. Regenerating a reference takes the original library, so the fixtures
are committed.
"""

import numpy as np

#: Expansion, output channels, blocks, first stride: the published MobileNetV2 table.
STAGES = ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 2), (6, 160, 3, 1), (6, 320, 1, 1))


def _norm(rng, weights, name, channels):
    weights[f"{name}.weight"] = rng.uniform(0.5, 1.5, channels).astype(np.float32)
    weights[f"{name}.bias"] = rng.normal(0.0, 0.1, channels).astype(np.float32)
    weights[f"{name}.running_mean"] = rng.normal(0.0, 0.1, channels).astype(np.float32)
    weights[f"{name}.running_var"] = rng.uniform(0.5, 1.5, channels).astype(np.float32)


def _conv(rng, weights, name, shape):
    fan_in = shape[1] * shape[2] * shape[3]
    weights[name] = rng.normal(0.0, np.sqrt(2.0 / fan_in), shape).astype(np.float32)


def _block(rng, weights, name, channels, expand):
    """One inverted residual's arrays, under the names the checkpoint gives them."""
    inside, outside = channels
    hidden, at = inside * expand, 0
    if expand != 1:
        _conv(rng, weights, f"{name}.0.weight", (hidden, inside, 1, 1))
        _norm(rng, weights, f"{name}.1", hidden)
        at = 3
    _conv(rng, weights, f"{name}.{at}.weight", (hidden, 1, 3, 3))
    _norm(rng, weights, f"{name}.{at + 2}", hidden)
    _conv(rng, weights, f"{name}.{at + 4}.weight", (outside, hidden, 1, 1))
    _norm(rng, weights, f"{name}.{at + 5}", outside)


def tagger_weights(seed: int = 0) -> dict:
    """A full set of MobileNetV2 arrays with random values, named and shaped as in the checkpoint."""
    rng = np.random.default_rng(seed)
    weights: dict = {"logmel_extractor.melW": (np.abs(rng.normal(0.0, 1.0, (513, 64))) / 64.0).astype(np.float32)}
    _norm(rng, weights, "bn0", 64)
    _conv(rng, weights, "features.0.0.weight", (32, 1, 3, 3))
    _norm(rng, weights, "features.0.2", 32)
    index, inside = 1, 32
    for expand, outside, blocks, _stride in STAGES:
        for _ in range(blocks):
            _block(rng, weights, f"features.{index}.conv", (inside, outside), expand)
            index, inside = index + 1, outside
    _conv(rng, weights, f"features.{index}.0.weight", (1280, inside, 1, 1))
    _norm(rng, weights, f"features.{index}.1", 1280)
    weights["fc1.weight"] = rng.normal(0.0, np.sqrt(2.0 / 1280), (1024, 1280)).astype(np.float32)
    weights["fc1.bias"] = rng.normal(0.0, 0.1, 1024).astype(np.float32)
    # Small enough that the 527 probabilities spread over (0, 1) instead of pinning at the ends.
    weights["fc_audioset.weight"] = rng.normal(0.0, 0.002, (527, 1024)).astype(np.float32)
    weights["fc_audioset.bias"] = rng.normal(0.0, 1.0, 527).astype(np.float32)
    return weights


def tagger_clips(seed: int = 1) -> np.ndarray:
    """Three 2 s clips at 32 kHz: noise, a tone with harmonics, and a chirp over quiet noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(64000) / 32000.0
    tone = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 3300 * t)
    chirp = 0.4 * np.sin(2 * np.pi * (100 + 2000 * t) * t) + 0.01 * rng.normal(size=64000)
    return np.stack([0.1 * rng.normal(size=64000), tone, chirp]).astype(np.float32)


def voice_wave(seed: int = 2) -> np.ndarray:
    """One second at 16 kHz: a voiced-like harmonic stack with a DC offset, over noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(16000) / 16000.0
    wave = sum(0.2 / k * np.sin(2 * np.pi * 140 * k * t) for k in range(1, 12)) + 0.02 * rng.normal(size=16000) + 0.05
    return wave.astype(np.float32)
