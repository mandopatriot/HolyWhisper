"""The sound prepared in pieces against faster-whisper's own preparation. Only where the library is installed."""

import numpy as np
import pytest

from modules.inference.engines import fw_features


@pytest.mark.parametrize("mels", [80, 128])
def test_the_same_as_the_library(monkeypatch, mels):
    faster_whisper = pytest.importorskip("faster_whisper")
    extractor = pytest.importorskip("faster_whisper.feature_extractor").FeatureExtractor
    whole = getattr(extractor.__call__, "__wrapped__", extractor.__call__)
    monkeypatch.setattr(extractor, "__call__", whole)
    fw_features.in_pieces(faster_whisper.WhisperModel)
    assert extractor.__call__ is not whole
    sound = (np.random.default_rng(4).normal(0, 0.1, 16000 * 100 + 77) * np.linspace(0, 1, 16000 * 100 + 77)).astype(np.float32)
    ours = extractor(feature_size=mels)
    expected, pieces = whole(extractor(feature_size=mels), sound), ours(sound)
    assert (pieces.shape, pieces.dtype) == (expected.shape, expected.dtype)
    np.testing.assert_allclose(pieces, expected, rtol=0, atol=1e-6)
