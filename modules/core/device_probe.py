"""Decide whether an accelerator can execute the model, before the service claims it can.

The Intel NPU builds a WhisperPipeline and only fails at inference, so "the pipeline
loaded" is not evidence the device works. Without a check the service starts healthy,
prints `ASR Runtime: OpenVINO (NPU)`, and returns HTTP 500 for every request.

The check is metadata, not a trial run. Actually compiling Whisper on the NPU takes longer
than any sane startup budget (a first attempt blew a 180s timeout), and a timeout answers
"unknown" rather than "unusable". Reading the IR answers exactly the right question in
milliseconds: the NPU plugin rejects dynamic shapes, and this model's IR is dynamic, which
is precisely why execution fails with `ZE_RESULT_ERROR_UNKNOWN` at the Level Zero layer.

`read_model` parses XML on the host and creates no device context, so this is safe to call
in the main process -- unlike compiling, which is what engine isolation exists to keep out.
"""

import importlib
import logging
import os

logger = logging.getLogger(__name__)

_IR_PARTS = ("openvino_encoder_model.xml", "openvino_decoder_model.xml")

#: CTranslate2 types for an NVIDIA card, best first. It has float16 from Volta on (compute capability 7.0) and
#: refuses to load it on an older card, int8 also on the GTX 10 series (6.1), and float32 everywhere.
_CUDA_COMPUTE_TYPES = ("float16", "int8_float32", "float32")


def cuda_compute_type(cards: int) -> tuple[str, str]:
    """``(the type, why)`` for ASR_COMPUTE_TYPE=AUTO on this host's ``cards`` NVIDIA cards: float16 when all of them have it."""
    try:
        ct2 = importlib.import_module("ctranslate2")
        supported = set.intersection(*(set(ct2.get_supported_compute_types("cuda", index)) for index in range(cards)))
    except (ImportError, AttributeError, ValueError, TypeError, RuntimeError, OSError) as exc:
        return "float16", f"AUTO (CTranslate2 didn't say what the card supports: {exc})"
    picked = next((name for name in _CUDA_COMPUTE_TYPES if name in supported), "float16")
    return picked, f"AUTO (the card supports {', '.join(sorted(supported))})"


def _dynamic_inputs(core, path: str, part: str) -> list[str] | None:
    """This IR file's dynamically-shaped inputs, empty when static, None when unreadable.

    The three answers have to stay distinct. An empty list previously meant both "inspected
    and fully static" and "could not be read at all", so a wholly unreadable IR counted as
    inspected-and-fine and the probe reported the NPU as usable -- the permissive answer
    reached by the one path that has verified nothing.
    """
    try:
        model = core.read_model(path)
        # Inside the guard, not after it: an IR that parses can still fail on inspection --
        # ``any_name`` raises when a port has no unique name, and reading a partial shape
        # goes back through the plugin. Left outside, those escaped as an unhandled error
        # from config import, which is exactly what returning None exists to avoid.
        return [f"{p.any_name}{p.get_partial_shape()}" for p in model.inputs if p.get_partial_shape().is_dynamic]
    except (RuntimeError, OSError) as exc:
        logger.warning("[Probe] Could not read %s (%s); cannot judge the NPU on it.", part, exc)
        return None


def _open_core():
    """Return an OpenVINO Core, or None when OpenVINO is unavailable or unusable.

    Both failure points are folded together because the caller treats them identically:
    the import fails with OSError when a plugin's shared library cannot be loaded and with
    RuntimeError when the runtime initialises but is unusable, and constructing the Core
    loads every installed plugin, so a broken GPU or NPU plugin throws there instead.
    Left unguarded either one escaped this probe during config import and aborted startup,
    on precisely the hosts the permissive fallback exists to keep serving.

    "Cannot check" is not "is fine". The caller's permissive answer must never be the
    silent one, because a swallowed answer looks exactly like a verified NPU and puts the
    wrong device on the banner -- hence the warning here rather than at the call site.
    """
    try:
        # importlib, so the deferral needs no inline suppression: openvino is absent from
        # the non-Intel images entirely, and importing it at module load would make this
        # module unimportable there rather than returning the permissive None below.
        return importlib.import_module("openvino").Core()
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning("[Probe] openvino is unavailable or unusable (%s); cannot judge the NPU.", exc)
        return None


def _inspect_ir_parts(core, model_dir: str) -> list[tuple[str, list[str] | None]]:
    """Every IR part ``model_dir`` should hold, paired with its dynamic-shape verdict.

    The verdict is None for a part that could not be read, which the caller keeps distinct
    from "read and static": an unreadable IR has verified nothing about the device.

    A part that is *absent* gets the same None verdict rather than being skipped. Whisper
    needs both the encoder and the decoder, and skipping the missing one meant a
    half-provisioned export -- encoder written, decoder still downloading -- inspected
    clean and cleared the NPU on half the evidence, logging "1 IR file(s) inspected, all
    statically shaped". Absence proves as little about the device as unreadability does.
    ``npu_can_execute`` separates the entirely-absent case before calling this, so "no IR
    yet" is still reported differently from "this IR is incomplete".
    """
    results = []
    for part in _IR_PARTS:
        path = os.path.join(model_dir, part)
        results.append((part, _dynamic_inputs(core, path, part) if os.path.exists(path) else None))
    return results


def _readable_count(inspections: list[tuple[str, list[str] | None]]) -> int:
    """How many IR parts were actually read, as opposed to merely present."""
    return sum(1 for _part, dynamic in inspections if dynamic is not None)


def _blocking_reason(inspections: list[tuple[str, list[str] | None]], model_dir: str) -> str:
    """Why the NPU cannot run this IR, or empty when nothing inspected blocks it.

    Two distinct blockers: a dynamically-shaped part, which the NPU plugin rejects outright,
    and a part that could not be read, which has proven nothing about the device.

    ANY unreadable part blocks, not only an entirely unreadable IR. Whisper needs both the
    encoder and the decoder, so an IR whose encoder reads as static while its decoder cannot
    be read at all is not evidence the NPU can execute it -- and the previous
    "every part is unreadable" test let exactly that case through, reporting "all statically
    shaped" on half the evidence.
    """
    return _dynamic_shape_reason(inspections) or _unreadable_part_reason(inspections, model_dir)


def _dynamic_shape_reason(inspections: list[tuple[str, list[str] | None]]) -> str:
    """The first dynamically-shaped part, which the NPU plugin rejects outright."""
    for part, dynamic in inspections:
        if dynamic:
            shapes = ", ".join(dynamic[:3])
            return f"{part} has dynamic input shapes ({shapes}) and the NPU plugin requires static upper bounds"
    return ""


def _unreadable_part_reason(inspections: list[tuple[str, list[str] | None]], model_dir: str) -> str:
    """Any part that could not be read, which has proven nothing about the device."""
    unreadable = [part for part, dynamic in inspections if dynamic is None]
    if not unreadable:
        return ""
    parts = ", ".join(unreadable)
    return f"OpenVINO IR part(s) {parts} under {model_dir} are present but unreadable, so the NPU cannot be shown to execute them"


def _scan_ir_shapes(core, model_dir: str) -> tuple[int, str]:
    """Inspect every IR part present, returning (files read, first blocking reason).

    The count is of parts actually *read*, not merely present. A part that could not be read
    used to count as inspected-and-fine, so a wholly unreadable IR reported the NPU as
    usable -- the permissive answer reached by the one path that has verified nothing.
    """
    inspections = _inspect_ir_parts(core, model_dir)
    reason = _blocking_reason(inspections, model_dir)
    if reason:
        return len(inspections), reason
    return _readable_count(inspections), ""


def _unprovisioned_ir_reason(model_dir: str) -> str:
    """Why an IR that is not on disk at all blocks the NPU, or "" when some part exists.

    Checked on the filesystem before anything is inspected, so "not provisioned yet" stays
    distinguishable from "provisioned but incomplete": _inspect_ir_parts reports a missing
    part as unverified, which would otherwise render the two identically despite having
    different causes and different fixes.

    The IR is usually absent at this point: weights are provisioned in the background, after
    the scheduler has already snapshotted its unit pool, so waiting for them is not an
    option. Defaulting to "usable" here is what let the NPU onto the banner three times
    over. Every OpenVINO Whisper export produced by optimum is dynamic-shaped and therefore
    unexecutable on the NPU, so absence of evidence is not evidence the device works --
    assume the documented limitation holds. A genuinely static custom export is inspected
    and honoured on the next start, once its files exist.
    """
    if any(os.path.exists(os.path.join(model_dir, part)) for part in _IR_PARTS):
        return ""
    return (
        f"no OpenVINO IR to inspect under {model_dir} yet, and the standard Whisper "
        "export is dynamic-shaped, which the NPU plugin cannot execute"
    )


def npu_can_execute(model_dir: str) -> tuple[bool, str]:
    """Return whether the Intel NPU can run the IR in ``model_dir``, and why not if it cannot."""
    core = _open_core()
    if core is None:
        return True, ""

    reason = _unprovisioned_ir_reason(model_dir)
    if reason:
        return False, reason

    inspected, reason = _scan_ir_shapes(core, model_dir)
    if reason:
        return False, reason
    logger.info("[Probe] NPU: %d IR file(s) inspected, all statically shaped.", inspected)
    return True, ""
