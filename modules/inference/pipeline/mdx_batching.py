"""Batched MDX demixing: several overlapping windows per model call.

audio-separator 0.48.0's ``MDXSeparator.demix`` sends one window per model call. Its
``batch_size`` splits a tensor that only ever holds one window, so it never batches.
HQ_3's ONNX graph has a dynamic batch axis, so stacking windows lets the GPU run them
together. Window placement, Hann weights, overlap-add and trims are the same as
``demix``'s, so the stem matches it up to float rounding.
"""

import contextlib
import functools
import importlib
import logging
import sys
import types

import numpy as np

from modules.core import config_uvr, utils
from modules.inference.pipeline import onnx_session_watch

logger = logging.getLogger(__name__)


def finish_load(model_instance, seen_before: int, batch_size: int | None = None) -> None:
    """After a separator model loads: warn about an unseen session, quiet its bars, then batch its demix."""
    _bars_only_on_a_terminal(model_instance)
    onnx_session_watch.warn_if_session_unseen(model_instance, seen_before)
    install(model_instance, config_uvr.UVR_MDX_BATCH_SIZE if batch_size is None else batch_size)


def _bars_only_on_a_terminal(model_instance) -> None:
    """Drop audio-separator's progress bars where nobody watches them live: docker logs keep every step as text.

    MDX, MDXC and VR models all go through such a bar, so each step also tells the worker that the separation gets on. They
    only loop over it, so a plain iterator will do. Demucs would call it another way, but our images can't load a Demucs
    model (diffq is left out).
    """
    module = sys.modules.get(type(model_instance).__module__)
    tqdm = getattr(module, "tqdm", None)
    if isinstance(tqdm, type):  # not yet wrapped
        quiet = functools.partial(tqdm, disable=None)  # None: only when stderr isn't a terminal
        setattr(module, "tqdm", lambda *args, **options: map(_got_on, quiet(*args, **options)))


def _got_on(step=None):
    """Tell the isolated worker, if this is its separation thread, that a step begins. A card that hangs begins no other."""
    sink = getattr(utils.THREAD_CONTEXT, "uvr_progress_sink", None)
    if sink:
        sink.beat()
    return step


def _is_mdx(model_instance) -> bool:
    """True for an audio-separator MDX model, the only architecture this loop matches."""
    needed = ("demix", "run_model", "initialize_model_settings")
    return model_instance is not None and all(callable(getattr(model_instance, name, None)) for name in needed)


def _batch_axis_is_dynamic(model_path, loader=None) -> bool | None:
    """Whether the ONNX model's first input takes any batch size, read from the file.

    Some MDX exports fix the batch axis at 1, and stacking windows would fail on them.
    None when the file can't be read. ``loader`` stands in for ``onnx.load`` in tests.
    """
    try:
        load = loader or importlib.import_module("onnx").load
        dim = load(model_path, load_external_data=False).graph.input[0].type.tensor_type.shape.dim[0]
    except (ImportError, OSError, ValueError, IndexError, AttributeError) as exc:
        logger.warning("[UVR] Could not read the batch axis of %s (%s); keeping one window per model call", model_path, exc)
        return None
    return not dim.HasField("dim_value")


def install(model_instance, batch_size: int, loader=None) -> bool:
    """Replace the model's demix with the batched loop when the batch is above 1 and the model takes it."""
    if batch_size <= 1 or not _is_mdx(model_instance):
        return False
    model_path = getattr(model_instance, "model_path", None)
    dynamic = _batch_axis_is_dynamic(model_path, loader)
    if dynamic is False:
        logger.warning("[UVR] %s has a fixed batch axis; keeping one window per model call", model_path)
    if not dynamic:
        return False
    single_window_demix = model_instance.demix

    def demix(self, mix, is_match_mix=False):
        if is_match_mix:  # a different chunk size and overlap; left to the library
            return single_window_demix(mix, is_match_mix=True)
        return batched_demix(self, mix, batch_size)

    model_instance.demix = types.MethodType(demix, model_instance)
    logger.info("[UVR] Demixing %d windows per model call", batch_size)
    return True


def _torch_tensor_and_context(model_instance):
    """Convert a numpy batch to a tensor on the model's device, and torch's no_grad context."""
    torch = importlib.import_module("torch")
    device = getattr(model_instance, "torch_device", None)

    def to_tensor(batch):
        tensor = torch.from_numpy(batch)
        return tensor.to(device) if device is not None else tensor

    return to_tensor, torch.no_grad()


def _padded_mixture(mix: np.ndarray, chunk: int, trim: int) -> np.ndarray:
    """The mix with demix's padding: trim zeros before, enough after to fill whole windows."""
    gen = chunk - 2 * trim
    pad = gen + trim - (mix.shape[-1] % gen)
    return np.concatenate((np.zeros((2, trim), dtype="float32"), mix, np.zeros((2, pad), dtype="float32")), 1)


def _window_batch(mixture: np.ndarray, starts: list[int], chunk: int, batch_size: int) -> np.ndarray:
    """Windows starting at ``starts``, zero-padded to a fixed batch so the graph keeps one shape."""
    batch = np.zeros((batch_size, 2, chunk), dtype="float32")
    for row, start in enumerate(starts):
        end = min(start + chunk, mixture.shape[-1])
        batch[row, :, : end - start] = mixture[:, start:end]
    return batch


def _accumulate(result, divider, outputs, starts, *, chunk: int, overlap: float) -> None:
    """Overlap-add each window's output with demix's Hann weighting."""
    length = result.shape[-1]
    for row, start in enumerate(starts):
        end = min(start + chunk, length)
        size = end - start
        part = np.array(outputs[row][..., :size], dtype=np.float32)
        if overlap != 0:
            window = np.tile(np.hanning(size)[None, :], (2, 1))
            part *= window
            divider[..., start:end] += window
        else:
            divider[..., start:end] += 1
        result[..., start:end] += part


def batched_demix(model_instance, mix: np.ndarray, batch_size: int, to_tensor=None) -> np.ndarray:
    """demix with ``batch_size`` windows per model call. ``to_tensor`` is for tests without torch."""
    model_instance.initialize_model_settings()
    chunk, trim, overlap = model_instance.chunk_size, model_instance.trim, model_instance.overlap
    context = contextlib.nullcontext()
    if to_tensor is None:
        to_tensor, context = _torch_tensor_and_context(model_instance)
    mixture = _padded_mixture(mix, chunk, trim)
    result = np.zeros((2, mixture.shape[-1]), dtype=np.float32)
    divider = np.zeros((2, mixture.shape[-1]), dtype=np.float32)
    starts = list(range(0, mixture.shape[-1], int((1 - overlap) * chunk)))
    with context:
        for first in range(0, len(starts), batch_size):
            _got_on()
            group = starts[first:][:batch_size]
            outputs = model_instance.run_model(to_tensor(_window_batch(mixture, group, chunk, batch_size)))
            _accumulate(result, divider, outputs, group, chunk=chunk, overlap=overlap)
    return (result / divider)[:, trim:-trim][:, : mix.shape[-1]]
