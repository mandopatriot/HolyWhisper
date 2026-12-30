"""Where each engine's weights live, and which engine drives which unit.

Whisper weights exist in two incompatible shapes -- a CTranslate2 directory and an OpenVINO
IR directory. A hybrid host runs two engines at once and therefore needs both resolved
simultaneously, which is why this is a table rather than a single path.

Split out of ``config.py`` to keep that module inside the project's module-length limit.
"""

from __future__ import annotations

import os

from modules.core import engine_registry

#: On a host whose ASR runs on the CPU, the default Whisper weights are large-v3-turbo instead of
#: large-v3: about 3x faster on dev01 at the same WER on five episodes, with up to 1.5% fewer
#: spoken lines kept (docs/TUNING.md, "large-v3-turbo on the CPU"). They get their own cache
#: directory, so switching between the two never mixes weights. An explicit ASR_MODEL wins.
#: The full repository id, not faster-whisper's "large-v3-turbo": the pin below is a commit of this one.
CPU_DEFAULT_REPO = "dropbox-dash/faster-whisper-large-v3-turbo"
#: Where the default OpenVINO export lives in the cache: its own directory, so a cache that holds
#: the earlier default (large-v3, in "whisper-openvino") is never taken for turbo. That one stays
#: usable with ASR_MODEL=<cache>/whisper-openvino.
OV_CACHE_SUBDIR = "whisper-openvino-turbo"
#: The earlier default's directory: where an explicit large-v3 ASR_MODEL resolves on INTEL-WHISPER.
OV_LARGE_V3_SUBDIR = "whisper-openvino"
#: Where medium's export lives, for an ASR_MODEL that names MEDIUM_REPO on INTEL-WHISPER.
OV_MEDIUM_SUBDIR = "whisper-openvino-medium"
CPU_DEFAULT_CACHE_SUBDIR = "whisper-turbo"
#: The default (non-CPU) weights' directory.
CT2_CACHE_SUBDIR = "whisper"
#: Every directory in the cache that built-in Whisper weights are downloaded into.
WHISPER_CACHE_SUBDIRS = (CT2_CACHE_SUBDIR, CPU_DEFAULT_CACHE_SUBDIR, OV_CACHE_SUBDIR, OV_LARGE_V3_SUBDIR, OV_MEDIUM_SUBDIR)
#: The default (non-CPU) weights' repository, downloaded into the default cache directory.
DEFAULT_REPO = "Systran/faster-whisper-large-v3"
#: The other repository that INTEL-WHISPER has a built-in export for.
MEDIUM_REPO = "Systran/faster-whisper-medium"
#: What ASR_MODEL can be for INTEL-WHISPER to load a built-in export. Anything else is the operator's own folder.
OV_EXPORTED_REPOS = (DEFAULT_REPO, MEDIUM_REPO)
#: The revision each built-in repository is downloaded at (each one's latest on 2026-12-21).
CT2_REVISIONS = {
    DEFAULT_REPO: "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    CPU_DEFAULT_REPO: "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
}


def model_is_set(environ) -> bool:
    """Whether ASR_MODEL names a model: compose forwards an empty value when it isn't set, and that counts as unset."""
    return bool(str(environ.get("ASR_MODEL", "")).strip())


def cpu_turbo(*, asr_model_set: bool, asr_engine: str, device: str) -> bool:
    """Whether the default weights become large-v3-turbo: ASR_MODEL unset, and FASTER-WHISPER on the CPU."""
    return not asr_model_set and asr_engine == engine_registry.ENGINE_FASTER_WHISPER and str(device).upper() == "CPU"


def resolve_model_paths(
    *,
    asr_env: str,
    model_id: str,
    default_model: str,
    ov_cache_dir: str,
    ov_model_path: str,
    turbo: bool = False,
    ov_turbo: bool = True,
) -> dict:
    """Resolve the concrete weights path for ASR_ENGINE, plus the per-engine table.

    Weights are provisioned at runtime into the persistent cache volume rather than baked
    into the image, so the sentinels the engine-selection stage leaves behind ("OpenVINO",
    or the default HuggingFace id) are turned into real directories here.
    """
    ct2_cache_dir = os.path.join(ov_cache_dir, CPU_DEFAULT_CACHE_SUBDIR if turbo else CT2_CACHE_SUBDIR)
    ov_cache_model_dir, resolved_ov_model_path = _openvino_dirs(ov_cache_dir, ov_model_path, ov_turbo, asr_env)

    model_id = _resolve_model_id(
        model_id,
        default_model=default_model,
        ct2_cache_dir=ct2_cache_dir,
        ov_cache_model_dir=ov_cache_model_dir,
    )

    return {
        "MODEL_ID": model_id,
        "CT2_CACHE_DIR": ct2_cache_dir,
        #: The repository the default CT2 weights are downloaded from into CT2_CACHE_DIR.
        "CT2_REPO_ID": CPU_DEFAULT_REPO if turbo else DEFAULT_REPO,
        "OV_CACHE_MODEL_DIR": ov_cache_model_dir,
        "OV_MODEL_PATH": resolved_ov_model_path,
        #: Weights per engine, so a hybrid host can hand each unit the format its engine
        #: reads. Populated **only for default weights**: the comment used to say a custom
        #: ASR_MODEL keeps MODEL_ID, but the table was built unconditionally and
        #: model_id_for_engine reads it first, so in hybrid mode an operator's custom model
        #: was silently replaced by the default cache directory for every engine. Left empty
        #: for a custom model, which makes model_id_for_engine fall through to MODEL_ID.
        "MODEL_ID_BY_ENGINE": (
            {
                engine_registry.ENGINE_FASTER_WHISPER: ct2_cache_dir,
                engine_registry.ENGINE_INTEL_WHISPER: resolved_ov_model_path,
            }
            if asr_env == default_model
            else {}
        ),
    }


def _openvino_dirs(ov_cache_dir: str, ov_model_path: str, ov_turbo: bool, asr_env: str) -> tuple[str, str]:
    """``(the OpenVINO cache directory, the directory INTEL-WHISPER loads)``.

    ``ov_turbo`` is False when ASR_MODEL names a model: INTEL-WHISPER then loads large-v3's or
    medium's export from its own directory. A baked or legacy directory (OV_MODEL_LEGACY,
    "/models/whisper-openvino", is never mounted by compose) serves only the default.
    """
    named = OV_MEDIUM_SUBDIR if asr_env == MEDIUM_REPO else OV_LARGE_V3_SUBDIR
    cache_dir = os.path.join(ov_cache_dir, OV_CACHE_SUBDIR if ov_turbo else named)
    if ov_turbo and os.path.exists(ov_model_path):
        return cache_dir, ov_model_path
    return cache_dir, cache_dir


def _resolve_model_id(model_id: str, *, default_model: str, ct2_cache_dir: str, ov_cache_model_dir: str) -> str:
    """Turn the engine-selection stage's sentinels into a concrete weights location.

    Three shapes arrive here: the literal "OpenVINO" (handed straight to
    ov_genai.WhisperPipeline with nothing behind it), the default HuggingFace id, and a
    custom ASR_MODEL. Only the first two are rewritten; a custom model is passed through
    untouched, which is what makes an operator's own weights survive this stage.
    """
    if model_id == "OpenVINO":
        return ov_cache_model_dir
    if model_id == default_model:
        # Default weights resolve to the cache dir the provisioner downloads into.
        return ct2_cache_dir
    return model_id


def hybrid_is_usable(*, hybrid_engines: bool, model_id_by_engine: dict) -> bool:
    """Whether per-unit engines can actually be given weights each one can read.

    Hybrid mode hands an Intel unit INTEL-WHISPER, which reads an OpenVINO IR directory and
    nothing else. The per-engine table is populated only for the default model, so with a
    custom ASR_MODEL it is empty and model_id_for_engine falls through to MODEL_ID -- a
    CTranslate2 repo or path. The Intel unit was then handed CT2 weights, failed to load,
    and the operator's own model produced a half-dead pool. Without a table there is no
    hybrid; every unit runs the single resolved engine on the weights that were asked for.
    """
    return bool(hybrid_engines and model_id_by_engine)


def engine_for_unit(unit: dict, *, hybrid_engines: bool, asr_engine: str) -> str:
    """Return the ASR engine that should run on ``unit``.

    Outside hybrid mode every unit runs the single resolved ASR_ENGINE, preserving the
    non-hybrid behaviour exactly. In hybrid mode each unit runs the engine native to its
    silicon, which is only safe because the engines are isolated in separate processes.
    """
    if not hybrid_engines:
        return asr_engine
    if unit.get("type") in ("GPU", "NPU"):
        return engine_registry.ENGINE_INTEL_WHISPER
    return engine_registry.ENGINE_FASTER_WHISPER


def model_id_for_engine(engine: str, *, hybrid_engines: bool, model_id: str, model_id_by_engine: dict) -> str:
    """Return the weights path ``engine`` should load."""
    if not hybrid_engines:
        return model_id
    return model_id_by_engine.get(engine, model_id)


def engines_in_use(units: list, *, hybrid_engines: bool, asr_engine: str) -> list[str]:
    """Every engine this deployment will actually load, for provisioning."""
    if not hybrid_engines:
        return [asr_engine]
    return sorted({engine_for_unit(unit, hybrid_engines=True, asr_engine=asr_engine) for unit in units})
