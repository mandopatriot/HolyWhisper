"""The server's own MDX demix loop: audio-separator's, without the work nobody uses, and with batches.

audio-separator 0.48.0's ``MDXSeparator.demix`` does two things a graphics card has to wait for:

- It turns every window into a tensor through a Python list, and computes the Hann window again
  each time. That's most of the processor's work around the transforms.
- ``separate`` calls it a second time (``is_match_mix``) for a mix that is only used with
  ``invert_using_spec``. The whole sound is transformed there and back for nothing.

Its ``batch_size`` splits a tensor that only ever holds one window, so it never batches. HQ_3's
ONNX graph has a dynamic batch axis, so stacking windows lets the GPU run them together. Window
placement, Hann weights, overlap-add and trims are the same as ``demix``'s. With one window per
call the stem is the library's byte for byte, with more it matches up to float rounding.

``UVR_PREPARE_AHEAD`` lets the processor work while the card does: one thread more transforms the next
window, and the last one back, meanwhile. The windows are added up in their order, so the stem is the same.
"""

import contextlib
import functools
import importlib
import itertools
import logging
import sys
import threading
import types
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from modules.core import config_uvr, utils
from modules.inference.pipeline import onnx_session_watch

logger = logging.getLogger(__name__)


def finish_load(model_instance, seen_before: int, batch_size: int | None = None) -> None:
    """After a separator model loads: warn about an unseen session, quiet its bars, then give it the server's loop."""
    _bars_only_on_a_terminal(model_instance)
    onnx_session_watch.warn_if_session_unseen(model_instance, seen_before)
    ahead = config_uvr.UVR_PREPARE_AHEAD and _on_a_card(model_instance)
    install(model_instance, config_uvr.UVR_MDX_BATCH_SIZE if batch_size is None else batch_size, ahead=ahead)


def _on_a_card(model_instance) -> bool:
    """Whether the model runs on a graphics card or an NPU. On the processor there is nothing to do meanwhile."""
    providers = getattr(model_instance, "onnx_execution_provider", None) or ["CPUExecutionProvider"]
    return providers[0] != "CPUExecutionProvider"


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


def install(model_instance, batch_size: int, loader=None, ahead: bool = False) -> bool:
    """Replace the MDX model's demix with the server's loop. Any other architecture keeps its own."""
    if not _is_mdx(model_instance):
        return False
    windows = _windows_per_call(model_instance, batch_size, loader)
    in_turn = (_two_threads(model_instance) if ahead else None) or _one_after_another
    library_demix = model_instance.demix

    def demix(self, mix, is_match_mix=False):
        if not is_match_mix:
            return batched_demix(self, mix, windows, in_turn=in_turn)
        # Only invert_using_spec reads this mix. None and not the mix: a library that starts to use it fails in the open.
        return library_demix(mix, is_match_mix=True) if getattr(self, "invert_using_spec", True) else None

    model_instance.demix = types.MethodType(demix, model_instance)
    return True


def _windows_per_call(model_instance, batch_size: int, loader=None) -> int:
    """The batch the settings ask for, or 1 when the model's file doesn't take it."""
    if batch_size <= 1:
        return 1
    model_path = getattr(model_instance, "model_path", None)
    dynamic = _batch_axis_is_dynamic(model_path, loader)
    if dynamic is False:
        logger.warning("[UVR] %s has a fixed batch axis; keeping one window per model call", model_path)
    if not dynamic:
        return 1
    logger.info("[UVR] Demixing %d windows per model call", batch_size)
    return batch_size


def _two_threads(model_instance) -> Callable | None:
    """Let the model take one call at a time, whichever thread it comes from. None when the library has no such call."""
    model_run = getattr(model_instance, "model_run", None)
    if not callable(model_run):
        logger.warning("[UVR] This audio-separator has no model_run, so UVR_PREPARE_AHEAD is off")
        return None
    card, mine = threading.Lock(), threading.local()

    def alone(spectrum):
        with card:
            _do_what_waits(mine)
            return model_run(spectrum)

    model_instance.model_run = alone
    logger.info("[UVR] The processor prepares the next window while the card works on this one")
    return functools.partial(_in_two_threads, mine=mine)


def _do_what_waits(mine: threading.local) -> None:
    """Call, once, what this thread has put off until it has the card."""
    vars(mine).pop("put_off", lambda: None)()


def _one_after_another(run: Callable, add: Callable, groups: list) -> None:
    """``add`` what ``run`` makes of each group."""
    for group in groups:
        add(run(group), group)


def _in_two_threads(run: Callable, add: Callable, groups: list, *, mine: threading.local) -> None:
    """The same, but this thread and one more take turns with the groups.

    Most of ``run`` is the model's call, and there's one at a time. While one thread waits for its call, the other transforms its
    last group back and its next one there. This thread adds them all up, in their order. At most three groups are in memory.

    The other thread gets its group when this one has the card. If both began at once, the later group could come to the card
    first, and then nobody would prepare anything during the second call.
    """
    try:
        with ThreadPoolExecutor(1, thread_name_prefix="uvr-ahead") as helper:
            before: list = []
            for own, others in itertools.zip_longest(groups[::2], ([group] for group in groups[1::2]), fillvalue=[]):
                begun: list = []
                mine.put_off = functools.partial(_hand_over, others, begun, functools.partial(helper.submit, run))
                outputs = run(own)
                _do_what_waits(mine)  # only if this library's run_model didn't call the model
                _add_all(before, add)
                add(outputs, own)
                before = begun
            _add_all(before, add)
    finally:
        vars(mine).clear()  # after an error before the model's call it would still ask for the closed helper


def _hand_over(groups: list, begun: list, submit: Callable) -> None:
    begun.extend((submit(group), group) for group in groups)


def _add_all(before: list, add: Callable) -> None:
    for outputs, group in before:
        add(outputs.result(), group)


def _torch_tensor_and_context(model_instance):
    """Convert a numpy batch to a tensor on the model's device, and torch's no_grad, which counts for one thread only."""
    torch = importlib.import_module("torch")
    device = getattr(model_instance, "torch_device", None)

    def to_tensor(batch):
        tensor = torch.from_numpy(batch)
        return tensor.to(device) if device is not None else tensor

    return to_tensor, torch.no_grad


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


@functools.lru_cache(maxsize=2)  # the whole window, and the last one of the piece at hand
def _hann(size: int) -> np.ndarray:
    """The overlap weights for both channels, in float64 as the library has them."""
    window = np.tile(np.hanning(size)[None, :], (2, 1))
    window.setflags(write=False)
    return window


def _accumulate(result, divider, outputs, starts, *, chunk: int, overlap: float) -> None:
    """Overlap-add each window's output with demix's Hann weighting."""
    length = result.shape[-1]
    for row, start in enumerate(starts):
        end = min(start + chunk, length)
        size = end - start
        part = np.array(outputs[row][..., :size], dtype=np.float32)
        if overlap != 0:
            window = _hann(size)
            part *= window
            divider[..., start:end] += window
        else:
            divider[..., start:end] += 1
        result[..., start:end] += part


def batched_demix(model_instance, mix: np.ndarray, batch_size: int, to_tensor=None, in_turn: Callable = _one_after_another) -> np.ndarray:
    """``demix`` with ``batch_size`` windows per model call. ``to_tensor`` is for tests without torch."""
    model_instance.initialize_model_settings()
    chunk, trim, overlap = model_instance.chunk_size, model_instance.trim, model_instance.overlap
    context: Callable = contextlib.nullcontext
    if to_tensor is None:
        to_tensor, context = _torch_tensor_and_context(model_instance)
    mixture = _padded_mixture(mix, chunk, trim)
    result = np.zeros((2, mixture.shape[-1]), dtype=np.float32)
    divider = np.zeros((2, mixture.shape[-1]), dtype=np.float32)
    starts = list(range(0, mixture.shape[-1], int((1 - overlap) * chunk)))

    def run(group):
        _got_on()  # from the helping thread it isn't told, so there every other window does it
        with context():
            return model_instance.run_model(to_tensor(_window_batch(mixture, group, chunk, batch_size)))

    def add(outputs, group):
        _accumulate(result, divider, outputs, group, chunk=chunk, overlap=overlap)

    in_turn(run, add, [starts[first:][:batch_size] for first in range(0, len(starts), batch_size)])
    return (result / divider)[:, trim:-trim][:, : mix.shape[-1]]
