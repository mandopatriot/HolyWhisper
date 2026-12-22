"""The NVIDIA NeMo models the PARAKEET engine can load, as plain data.

Every entry is an ONNX export served by onnx-asr, pinned to one Hugging Face revision. The
pin is the supply-chain guard: weights are fetched by this project's provisioning, never by
onnx-asr (which would follow the repository head), so what runs is exactly what was
validated. ``NEMO_MODEL`` may only name an entry here (see config_nemo).

No environment reads and no heavy imports: config_nemo, provisioning and the engine all
read this table.
"""

from __future__ import annotations

from dataclasses import dataclass

from modules.core import engine_registry

#: The 25 European languages Parakeet-TDT-0.6B-v3 was trained on, as
#: the ISO 639-1 codes the rest of the pipeline uses. Anything outside this set is routed to
#: the Whisper companion: the model does not fail on an unknown language, it transcribes
#: it into the nearest one it knows, which no caller could tell from a real transcript.
EU25 = frozenset(
    {
        "bg",
        "cs",
        "da",
        "de",
        "el",
        "en",
        "es",
        "et",
        "fi",
        "fr",
        "hr",
        "hu",
        "it",
        "lt",
        "lv",
        "mt",
        "nl",
        "pl",
        "pt",
        "ro",
        "ru",
        "sk",
        "sl",
        "sv",
        "uk",
    }
)

#: Model families by ONNX graph layout, which decides the decoder file onnx-asr opens.
ARCH_TDT = "tdt"  # Parakeet: FastConformer encoder + token-and-duration transducer


@dataclass(frozen=True)
class NemoModelSpec:
    """One loadable model and the languages it knows.

    Parakeet takes no language at all and decides internally, without reporting what it
    decided, and it cannot translate. onnx-asr returns a start time for every token.
    """

    name: str
    repo_id: str
    revision: str
    architecture: str
    languages: frozenset


_PARAKEET_V3 = NemoModelSpec(
    name="nemo-parakeet-tdt-0.6b-v3",
    repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
    revision="52f237ef8ceb35228717b31a9f689eec2b5d704b",
    architecture=ARCH_TDT,
    languages=EU25,
)

_PARAKEET_V2 = NemoModelSpec(
    name="nemo-parakeet-tdt-0.6b-v2",
    repo_id="istupakov/parakeet-tdt-0.6b-v2-onnx",
    revision="b76cc1dba0b71f95e3d41ef702a2be425461af83",
    architecture=ARCH_TDT,
    languages=frozenset({"en"}),
)

#: Every model, by its onnx-asr name.
CATALOG: dict[str, NemoModelSpec] = {spec.name: spec for spec in (_PARAKEET_V3, _PARAKEET_V2)}

#: Which catalog entries each engine may load.
FAMILY_MODELS: dict[str, tuple[str, ...]] = {
    engine_registry.ENGINE_PARAKEET: (_PARAKEET_V3.name, _PARAKEET_V2.name),
}

#: The model an engine loads when NEMO_MODEL is unset.
FAMILY_DEFAULT: dict[str, str] = {
    engine_registry.ENGINE_PARAKEET: _PARAKEET_V3.name,
}

_DECODER_STEM = {ARCH_TDT: "decoder_joint-model"}


def _suffix(quantization: str | None) -> str:
    return f".{quantization}" if quantization else ""


def required_files(spec: NemoModelSpec, quantization: str | None) -> list[str]:
    """The files onnx-asr opens for ``spec`` at ``quantization`` (None meaning fp32).

    The fp32 encoders exceed protobuf's 2 GB limit and keep their weights
    in an external ``encoder-model.onnx.data`` file beside the graph; the int8 ones do not.
    """
    suffix = _suffix(quantization)
    files = ["config.json", "vocab.txt", f"encoder-model{suffix}.onnx", f"{_DECODER_STEM[spec.architecture]}{suffix}.onnx"]
    if not quantization:
        files.append("encoder-model.onnx.data")
    return files


def required_files_for(spec: NemoModelSpec, quantizations) -> list[str]:
    """The union of :func:`required_files` over every quantization a deployment needs.

    One directory holds every variant of a model, and provisioning validates it as a whole:
    validating per variant would purge the directory -- and the variant already in it --
    whenever the other one was still missing.
    """
    files: list[str] = []
    for quantization in quantizations:
        files.extend(name for name in required_files(spec, quantization) if name not in files)
    return files
