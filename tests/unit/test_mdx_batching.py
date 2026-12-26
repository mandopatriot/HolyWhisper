"""The server's MDX loop gives the library's result, with less work and with several windows per call."""

import logging
import types
from unittest import mock

import numpy as np
import pytest

from modules.core import utils
from modules.inference.pipeline import mdx_batching, onnx_session_watch


def _onnx_loader(dim_value=None):
    """A stand-in for onnx.load whose first input has a fixed (dim_value) or named batch axis."""

    dim = types.SimpleNamespace(HasField=lambda name: name == "dim_value" and dim_value is not None)
    shape = types.SimpleNamespace(dim=[dim])
    first_input = types.SimpleNamespace(type=types.SimpleNamespace(tensor_type=types.SimpleNamespace(shape=shape)))
    return lambda _path, load_external_data=True: types.SimpleNamespace(graph=types.SimpleNamespace(input=[first_input]))


real_axis_check = mdx_batching._batch_axis_is_dynamic


@pytest.fixture(autouse=True)
def _dynamic_batch_axis(monkeypatch):
    """Models in these tests take any batch unless a test says otherwise."""
    monkeypatch.setattr(mdx_batching, "_batch_axis_is_dynamic", lambda _path, _loader=None: True)


class FakeMdx:
    """Stands in for audio-separator's MDXSeparator: small windows, a nonlinear 'model'."""

    def __init__(self, chunk=64, trim=8, overlap=0.25):
        self.chunk_size, self.trim, self.overlap = chunk, trim, overlap
        self.calls = []
        self.uses_pytorch_inference = False
        self.model_path = "hq3.onnx"
        self.invert_using_spec = False

    def initialize_model_settings(self):
        """The library sets chunk_size and trim here; the fake has them already."""

    def run_model(self, mix, is_match_mix=False):
        """A batch of windows in, a batch out; each window's output depends on that window only."""
        batch = np.asarray(mix, dtype=np.float32)
        self.calls.append(batch.shape[0])
        return np.tanh(3 * batch) + 0.1 * batch[..., ::-1]

    def demix(self, mix, is_match_mix=False):
        """audio-separator 0.48.0's demix, one window per call (numpy only)."""
        return library_demix(self, mix)


def library_demix(sep, mix):
    """A transcription of MDXSeparator.demix (0.48.0) for is_match_mix=False."""
    chunk_size, trim, overlap = sep.chunk_size, sep.trim, sep.overlap
    gen_size = chunk_size - 2 * trim
    pad = gen_size + trim - ((mix.shape[-1]) % gen_size)
    mixture = np.concatenate((np.zeros((2, trim), dtype="float32"), mix, np.zeros((2, pad), dtype="float32")), 1)
    step = int((1 - overlap) * chunk_size)
    result = np.zeros((1, 2, mixture.shape[-1]), dtype=np.float32)
    divider = np.zeros((1, 2, mixture.shape[-1]), dtype=np.float32)
    for i in range(0, mixture.shape[-1], step):
        start, end = i, min(i + chunk_size, mixture.shape[-1])
        size = end - start
        window = np.tile(np.hanning(size)[None, None, :], (1, 2, 1)) if overlap != 0 else None
        mix_part_ = mixture[:, start:end]
        if end != i + chunk_size:
            mix_part_ = np.concatenate((mix_part_, np.zeros((2, (i + chunk_size) - end), dtype="float32")), axis=-1)
        tar_waves = np.array(sep.run_model(np.array([mix_part_], dtype=np.float32)), dtype=np.float32)
        if window is not None:
            tar_waves[..., :size] *= window
            divider[..., start:end] += window
        else:
            divider[..., start:end] += 1
        result[..., start:end] += tar_waves[..., : end - start]
    tar_waves_ = np.vstack([result / divider])[:, :, trim:-trim]
    return np.concatenate(tar_waves_, axis=-1)[:, : mix.shape[-1]]


def _no_torch(_model):
    """Windows go to the fake model as they are."""
    return (lambda batch: batch), mdx_batching.contextlib.nullcontext()


def _mix(length, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, (2, length)).astype(np.float32)


@pytest.mark.parametrize("batch_size", [2, 3, 4, 16])
@pytest.mark.parametrize("overlap", [0.1, 0.25, 0.5])
@pytest.mark.parametrize("length", [40, 300, 1001])
def test_batched_demix_matches_the_library(batch_size, overlap, length):
    """Same stem as the single-window loop, for any batch, overlap and length."""
    mix = _mix(length)
    expected = library_demix(FakeMdx(overlap=overlap), mix)
    got = mdx_batching.batched_demix(FakeMdx(overlap=overlap), mix, batch_size, to_tensor=lambda batch: batch)
    assert got.shape == expected.shape == mix.shape
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("overlap", [0.0, 0.1, 0.25, 0.5])
@pytest.mark.parametrize("length", [3, 40, 48, 300, 1001])
def test_one_window_per_call_is_the_library_byte_for_byte(monkeypatch, overlap, length):
    """The default: not one bit of the stem differs, however the sound's end falls into the windows."""
    monkeypatch.setattr(mdx_batching, "_torch_tensor_and_context", _no_torch)
    ours, mix = FakeMdx(overlap=overlap), _mix(length)
    assert mdx_batching.install(ours, 1) is True
    assert ours.demix(mix).tobytes() == library_demix(FakeMdx(overlap=overlap), mix).tobytes()


def test_the_hann_window_is_computed_once_for_all_whole_windows(monkeypatch):
    """The library computes it for every window. Nobody may write into the one that's kept."""
    sizes, hanning = [], np.hanning
    monkeypatch.setattr(mdx_batching.np, "hanning", lambda size: sizes.append(size) or hanning(size))
    mdx_batching._hann.cache_clear()
    sep = FakeMdx()
    mdx_batching.batched_demix(sep, _mix(1001), 1, to_tensor=lambda batch: batch)
    assert len(sep.calls) > 20
    assert sizes.count(sep.chunk_size) == 1
    assert not mdx_batching._hann(sep.chunk_size).flags.writeable


def test_every_call_gets_a_full_batch():
    """The last group is padded, so the graph always sees one batch shape."""
    sep = FakeMdx(overlap=0.25)
    mdx_batching.batched_demix(sep, _mix(1001), 4, to_tensor=lambda batch: batch)
    single = FakeMdx(overlap=0.25)
    library_demix(single, _mix(1001))
    assert set(sep.calls) == {4}
    assert len(sep.calls) == -(-len(single.calls) // 4)


def test_every_call_is_a_sign_of_life(monkeypatch):
    """This loop has no bar of the library's. A separation without a sign is stopped at the limit for a hanging card."""
    life = mock.Mock()
    monkeypatch.setattr(utils.THREAD_CONTEXT, "uvr_progress_sink", life, raising=False)
    sep = FakeMdx(overlap=0.25)
    mdx_batching.batched_demix(sep, _mix(1001), 4, to_tensor=lambda batch: batch)
    assert life.beat.call_count == len(sep.calls) > 1


class RecordingMdx(FakeMdx):
    """A FakeMdx whose library demix says it ran, to see which loop a call reaches."""

    def demix(self, mix, is_match_mix=False):
        """The library's loop, reduced to a marker."""
        return ("library", is_match_mix)


def test_the_mix_nobody_reads_is_not_made():
    """separate asks for a second pass (is_match_mix). Its result is only read with invert_using_spec."""
    sep = RecordingMdx()
    assert mdx_batching.install(sep, 1) is True
    assert sep.demix("mix", is_match_mix=True) is None
    assert not sep.calls


@pytest.mark.parametrize("known", [True, False])
def test_the_second_pass_stays_where_the_library_reads_it(known):
    """With invert_using_spec, or a library that doesn't know it, the second pass is the library's own."""
    sep = RecordingMdx()
    if known:
        sep.invert_using_spec = True
    else:
        del sep.invert_using_spec
    mdx_batching.install(sep, 4)
    assert sep.demix("mix", is_match_mix=True) == ("library", True)


def test_install_skips_models_that_are_not_mdx():
    """A model without MDX's demix/run_model (VR, Demucs, nothing loaded) is left alone."""
    assert mdx_batching.install(None, 4) is False
    assert mdx_batching.install(types.SimpleNamespace(demix=lambda mix: mix), 4) is False


def test_installed_demix_uses_the_batched_loop(monkeypatch):
    """Through the installed method the batch reaches run_model."""
    sep = FakeMdx()
    monkeypatch.setattr(mdx_batching, "_torch_tensor_and_context", _no_torch)
    mdx_batching.install(sep, 3)
    sep.demix(_mix(500))
    assert set(sep.calls) == {3}


def test_finish_load_warns_and_installs(monkeypatch, caplog):
    """finish_load keeps the unseen-session warning and installs the configured batch."""
    monkeypatch.setattr(mdx_batching.config_uvr, "UVR_MDX_BATCH_SIZE", 4)
    sep = FakeMdx()
    with caplog.at_level(logging.INFO):
        mdx_batching.finish_load(sep, onnx_session_watch.sessions_seen())
    assert "outside the patched InferenceSession" in caplog.text
    assert "Demixing 4 windows per model call" in caplog.text


def test_fixed_batch_axis_keeps_one_window_per_call(monkeypatch, caplog):
    """A model whose batch axis is fixed at 1 isn't batched."""
    monkeypatch.setattr(mdx_batching, "_batch_axis_is_dynamic", real_axis_check)
    monkeypatch.setattr(mdx_batching, "_torch_tensor_and_context", _no_torch)
    sep = FakeMdx()
    with caplog.at_level(logging.WARNING):
        assert mdx_batching.install(sep, 4, loader=_onnx_loader(dim_value=1)) is True
    sep.demix(_mix(300))
    assert set(sep.calls) == {1}
    assert "fixed batch axis" in caplog.text


def test_batch_axis_reading():
    """A named axis is dynamic, a number is fixed, and an unreadable file is unknown (None)."""
    assert real_axis_check("m.onnx", _onnx_loader(None)) is True
    assert real_axis_check("m.onnx", _onnx_loader(1)) is False

    def broken(_path, load_external_data=True):
        raise OSError("gone")

    assert real_axis_check("m.onnx", broken) is None


def test_unreadable_model_is_not_reported_as_fixed(monkeypatch, caplog):
    """A read failure keeps one window per call with its own warning, not the fixed-axis one."""
    monkeypatch.setattr(mdx_batching, "_batch_axis_is_dynamic", real_axis_check)
    monkeypatch.setattr(mdx_batching, "_torch_tensor_and_context", _no_torch)

    def broken(_path, load_external_data=True):
        raise OSError("gone")

    sep = FakeMdx()
    with caplog.at_level(logging.WARNING):
        mdx_batching.install(sep, 4, loader=broken)
    sep.demix(_mix(300))
    assert set(sep.calls) == {1}
    assert "Could not read the batch axis" in caplog.text
    assert "fixed batch axis" not in caplog.text
