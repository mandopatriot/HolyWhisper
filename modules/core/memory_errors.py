"""How a device says that its memory is full."""

#: ONNX Runtime's arena allocator, or CUDA itself.
_MARKERS = ("failed to allocate memory", "out of memory", "bfcarena")


def is_out_of_memory(error: BaseException) -> bool:
    """Whether ``error`` is a device-memory shortage rather than work the device cannot do."""
    text = str(error).lower()
    return any(marker in text for marker in _MARKERS)
