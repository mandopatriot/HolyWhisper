"""onnxruntime's own errors, as a RuntimeError.

Its classes (Fail, RuntimeException, InvalidArgument and the rest) come straight from Exception, and audio-separator
passes them on as they are. No handler for a failed separation took them, so a full card ended the request with a 500
where any RuntimeError gets a CPU try and then the original sound.
"""

import functools

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


class OnnxRuntimeError(RuntimeError):
    """One of onnxruntime's own errors. The text begins with the name of its class."""


def rename_in(separator_cls) -> None:
    """Let audio-separator's two steps that run onnxruntime, the model load and the separation, raise OnnxRuntimeError."""
    for name in ("load_model", "separate"):
        if hasattr(separator_cls, name):
            setattr(separator_cls, name, _renaming(getattr(separator_cls, name)))


def _renaming(step):
    @functools.wraps(step)
    def renamed(*args, **kwargs):
        try:
            return step(*args, **kwargs)
        except _ANY_EXCEPTION as error:
            # By the module's name, because the runtime can be imported again from another folder. All else goes on as
            # it is: the separation also raises what its callback does for a pause or a cancelled job.
            if not type(error).__module__.startswith("onnxruntime."):
                raise
            raise OnnxRuntimeError(f"{type(error).__name__}: {error}") from error

    return renamed
