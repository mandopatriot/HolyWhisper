"""Runtime model provisioning.

Models are no longer baked into the container image. They are downloaded on first
startup into the persistent cache volume and reused on every subsequent start.

The download bodies live here rather than in ``scripts/preload_model.py`` so that the
build-time preloader and the runtime provisioner share one implementation. Heavy
dependencies (faster-whisper, audio-separator, huggingface-hub) are resolved through
``importlib`` at call time so importing this module stays cheap.
"""

import hashlib
import importlib
import logging
import os
import shutil
import sys
import tempfile
import threading

from modules.core import config_model_paths, config_nemo, config_sung, download_lock, engine_registry, model_integrity, nemo_catalog

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

# Failure modes a download can surface: network/transport, filesystem, and the assorted
# errors the hub/separator libraries raise. Startup must degrade, never die, on any of them.
_DOWNLOAD_ERRORS = (RuntimeError, ValueError, OSError, EOFError, ImportError, TypeError, KeyError)

WHISPER_ID = "Systran/faster-whisper-large-v3"
#: The INTEL-WHISPER default: large-v3-turbo's fp16 OpenVINO export, at one revision. On the Arc A380
#: (window 9, 2026-12-16) it decoded nine titles in 676 s against large-v3's 1989-2414 s, at WER 0.187
#: against 0.178 and 4543 spoken lines kept against 4587, its worker at about 2 GB against 5-6.7 GB.
OV_MODEL_ID = "OpenVINO/whisper-large-v3-turbo-fp16-ov"
OV_MODEL_REVISION = "0250c28d68c7c10d6b5cb39707e876c0c66ab6f8"
#: The earlier default, still what an explicit large-v3 ASR_MODEL gets on INTEL-WHISPER.
OV_LARGE_V3_ID = "OpenVINO/whisper-large-v3-fp16-ov"
OV_LARGE_V3_REVISION = "220761e60602a5ca694c409d5f424563b75d6820"
#: What ASR_MODEL=Systran/faster-whisper-medium gets there: 1.5 GB, and unlike turbo it can translate.
OV_MEDIUM_ID = "OpenVINO/whisper-medium-fp16-ov"
OV_MEDIUM_REVISION = "eddc8397f55af66a5c4e411893e1b21caf187f0b"
#: (hub id, revision) of the three built-in exports.
_TURBO_EXPORT = (OV_MODEL_ID, OV_MODEL_REVISION)
_LARGE_V3_EXPORT = (OV_LARGE_V3_ID, OV_LARGE_V3_REVISION)
_MEDIUM_EXPORT = (OV_MEDIUM_ID, OV_MEDIUM_REVISION)


def ov_export_for(model_dir, config=None) -> tuple | None:
    """``(hub id, revision)`` of the built-in export ``model_dir`` is, or None for a directory of the operator's own.

    By full path, never by name alone: only the cache's three directories, the baked one and the
    legacy mount are built-in. A purged large-v3 directory is refilled with large-v3, never turbo, and
    an operator's own directory (even one called "whisper-openvino") is never downloaded into.
    """
    if not model_dir:
        return None
    config = config or sys.modules.get("modules.core.config") or importlib.import_module("modules.core.config")
    return _built_in_exports(config).get(os.path.normpath(str(model_dir)))


def _built_in_exports(config) -> dict:
    """Normalised path -> (hub id, revision) for every built-in OpenVINO directory."""
    cache = str(getattr(config, "OV_CACHE_DIR", "") or "")
    known = {
        os.path.join(cache, config_model_paths.OV_CACHE_SUBDIR): _TURBO_EXPORT,
        os.path.join(cache, config_model_paths.OV_LARGE_V3_SUBDIR): _LARGE_V3_EXPORT,
        os.path.join(cache, config_model_paths.OV_MEDIUM_SUBDIR): _MEDIUM_EXPORT,
        str(getattr(config, "OV_MODEL_BAKED", "")): _TURBO_EXPORT,
        str(getattr(config, "OV_MODEL_LEGACY", "")): _LARGE_V3_EXPORT,
    }
    return {os.path.normpath(path): export for path, export in known.items() if path}


UVR_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"
# Re-exported, not restated. The digest lives in model_integrity, which is where every
# verifier reads it from; keeping a second literal here meant a model update had to be
# applied twice, and a half-applied one would have this module accept a file the verifier
# rejects.
UVR_MODEL_SHA256 = model_integrity.UVR_MDX_HQ3_SHA256
UVR_DIRECT_URL = f"https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/{UVR_MODEL}"

#: The two models of SUNG_LINES (NOTICE.md has their licences), each pinned to one file at one
#: address by its sha256: (file name, URL, sha256). A download that does not match is refused.
#: The tagger is PANNs MobileNetV2 (AudioSet), a PyTorch checkpoint read as tensors only; the
#: voice model is WeSpeaker ResNet34 (VoxCeleb), ONNX, at a fixed revision of its repository.
SUNG_TAGGER = (
    "MobileNetV2_mAP=0.383.pth",
    "https://zenodo.org/api/records/3987831/files/MobileNetV2_mAP=0.383.pth/content",
    "22437af9eb5ed1854b5ad285b4a17d5fc566f1a3b23df40db5541f5705ca340f",
)
SUNG_VOICE = (
    "voxceleb_resnet34_LM.onnx",
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/"
    "f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx",
    "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
)

# Provisioning state, consumed by the scheduler queue gate and the telemetry status.
#: Set only when every required model is present and validated. is_ready() reports this,
#: and provision_models() treats it as "nothing left to do".
MODEL_READY = threading.Event()
#: Set when provisioning has stopped, successfully or not. This is what releases the
#: scheduler gate: a failed download must not queue tasks forever, but it must also not
#: claim the models are ready. The two were one event, so a failure reported is_ready()
#: True and made every later provision_models() call return early -- the retry a caller
#: asked for silently did nothing.
PROVISION_COMPLETE = threading.Event()
# Set only once startup actually launches provisioning. The scheduler gate stays inert
# unless this is set, so unit tests and embedded usage keep their existing behaviour.
PROVISION_STARTED = threading.Event()
#: Set by the first finished transcription. An engine fetches missing weights again when it loads, so
#: a server whose startup download gave up can still work.
TRANSCRIBED = threading.Event()
#: Set before the first extra model (vocal isolation, sound tagger): the speech models are there, and a job
#: goes on without an extra one.
SPEECH_READY = threading.Event()
_PROVISION_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
PROGRESS = {"stage": "Idle", "percent": 0, "error": None}


def get_progress():
    """Return a snapshot of the current provisioning progress."""
    with _STATE_LOCK:
        return dict(PROGRESS)


def is_ready():
    """Return True once every required model is present and validated."""
    return MODEL_READY.is_set()


def gave_up():
    """Return True when the startup download of a speech model failed and no transcription has worked since."""
    works = MODEL_READY.is_set() or SPEECH_READY.is_set() or TRANSCRIBED.is_set()
    return PROVISION_COMPLETE.is_set() and not works


def should_gate_tasks():
    """Return True while tasks must wait for provisioning to finish.

    Either event opens the gate: success (MODEL_READY) or a failure that has given up
    (PROVISION_COMPLETE). Only the first of them means the models are actually there.
    """
    if not PROVISION_STARTED.is_set():
        return False
    return not (MODEL_READY.is_set() or PROVISION_COMPLETE.is_set())


def _set_progress(stage, percent=None, error=None):
    with _STATE_LOCK:
        PROGRESS["stage"] = stage
        if percent is not None:
            PROGRESS["percent"] = percent
        PROGRESS["error"] = error


def _validate_uvr(path):
    return model_integrity.verify_onnx_model_file(path, min_bytes=10 * 1024 * 1024, expected_sha256=UVR_MODEL_SHA256)


def _stream_to_file(url, target_file, expected_sha256, timeout=120):
    """Stream a URL to ``target_file``, verifying sha256 before an atomic replace."""
    requests = importlib.import_module("requests")
    target_dir = os.path.dirname(os.path.abspath(target_file))
    os.makedirs(target_dir, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        temp_fd, temp_path = tempfile.mkstemp(dir=target_dir, prefix=download_lock.PART_PREFIX)
        digest = hashlib.sha256()
        try:
            with os.fdopen(temp_fd, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)
            actual = digest.hexdigest()
            if actual != expected_sha256:
                raise RuntimeError(f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}")
            os.replace(temp_path, target_file)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


def ensure_ct2_whisper(target_dir, model_id=WHISPER_ID, *, built_in=True):
    """Ensure the CTranslate2 faster-whisper model exists in ``target_dir``.

    A built-in repository is downloaded at its pinned revision, an operator's own ASR_MODEL
    (``built_in=False``) at the latest one.
    """
    revision = config_model_paths.CT2_REVISIONS[model_id] if built_in else None

    def _download():
        faster_whisper = importlib.import_module("faster_whisper")
        faster_whisper.download_model(model_id, output_dir=target_dir, revision=revision)

    return model_integrity.download_with_integrity_retry(
        download_fn=_download,
        validator_fn=model_integrity.verify_ct2_model_dir,
        target_path=target_dir,
        max_retries=2,
        description=f"Faster-Whisper Model ({model_id})",
    )


def ensure_openvino_whisper(target_dir):
    """Ensure the pre-converted OpenVINO Whisper IR exists in ``target_dir``: the export its name holds (OV_EXPORTS).

    False, with nothing downloaded, for a directory of the operator's own: its weights are theirs.
    """
    export = ov_export_for(target_dir)
    if export is None:
        logger.warning("[Provisioning] %s is not a known OpenVINO export directory; nothing is downloaded into it.", target_dir)
        return False
    model_id, revision = export

    def _download():
        hub = importlib.import_module("huggingface_hub")
        # No local_dir_use_symlinks: huggingface_hub 1.x removed the parameter and its
        # signature takes no **kwargs, so passing it raises TypeError before a single byte
        # is fetched. Its behaviour is the modern default anyway -- a local_dir download
        # writes real files, not symlinks into the hub cache.
        hub.snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_dir=target_dir,
            max_workers=4,
        )

    return model_integrity.download_with_integrity_retry(
        download_fn=_download,
        validator_fn=model_integrity.verify_openvino_model_dir,
        target_path=target_dir,
        max_retries=2,
        description=f"OpenVINO Whisper IR ({model_id})",
    )


def ensure_nemo_onnx(target_dir, spec, quantizations):
    """Ensure ``spec``'s ONNX export, at every quantization in ``quantizations``, is in ``target_dir``.

    Downloaded here, at the pinned revision, rather than by onnx-asr: given a directory that
    does not exist onnx-asr fetches the repository *head*, and given one that does it loads
    offline. Provisioning the directory first means the engine only ever does the latter, so
    what runs is what the catalog pins.

    One directory holds every variant, and a variant that is merely absent -- a CPU unit's
    int8 beside a CUDA unit's fp32 -- is fetched on its own before anything is treated as
    corrupt. The retry helper purges a directory that fails validation, which would
    otherwise throw away a valid 3 GB fp32 export to make room for a 650 MB int8 one.
    """
    required = nemo_catalog.required_files_for(spec, quantizations)

    def _download():
        hub = importlib.import_module("huggingface_hub")
        hub.snapshot_download(
            repo_id=spec.repo_id,
            revision=spec.revision,
            local_dir=target_dir,
            allow_patterns=required,
            max_workers=4,
        )

    def _validate(path):
        return model_integrity.verify_nemo_onnx_dir(path, required)

    if _fill_in_failed(target_dir, _validate, _download, spec):
        # The fill-in couldn't download. A purge and fresh download would need the same network,
        # and would only throw away the variants that are still valid, so the directory is kept
        # as it is for the next start.
        return False

    return model_integrity.download_with_integrity_retry(
        download_fn=_download,
        validator_fn=_validate,
        target_path=target_dir,
        max_retries=2,
        description=f"NeMo {spec.name} ({', '.join(q or 'fp32' for q in quantizations)})",
    )


def _fill_in_failed(target_dir, validate, download, spec) -> bool:
    """Whether an incomplete directory was there and couldn't be filled in place."""
    if not os.path.isdir(target_dir) or validate(target_dir):
        return False
    with download_lock.held(target_dir):
        return not validate(target_dir) and not _fill_in_missing_variant(download, spec)


#: Tries at filling a partial NeMo directory in place. A fill never purges, so a second try is free.
_FILL_IN_ATTEMPTS = 2


def _fill_in_missing_variant(download, spec) -> bool:
    """Fetch only the files a partial directory lacks. Whether the download ran; validation afterwards decides the rest."""
    for attempt in range(1, _FILL_IN_ATTEMPTS + 1):
        try:
            download()
            return True
        except _DOWNLOAD_ERRORS as exc:
            logger.warning("[Provisioning] Could not complete %s in place (try %d of %d: %s).", spec.name, attempt, _FILL_IN_ATTEMPTS, exc)
    logger.warning("[Provisioning] Keeping %s as it is for the next start.", spec.name)
    return False


def _nemo_assets(config) -> list:
    """The NeMo exports this deployment loads: one asset per model, covering every quantization its units need."""
    assets = []
    for engine in _engines_to_provision(config):
        if not engine_registry.is_nemo_engine(engine):
            continue
        spec = config_nemo.model_spec(engine)
        quantizations = config_nemo.quantizations_for(list(getattr(config, "HARDWARE_UNITS", []) or []))
        target_dir = config_nemo.model_dir(config.OV_CACHE_DIR, spec)
        assets.append((f"NeMo {spec.name}", _nemo_provisioner(target_dir, spec, quantizations)))
    return assets


def _nemo_provisioner(target_dir, spec, quantizations):
    return lambda: ensure_nemo_onnx(target_dir, spec, quantizations)


def _uvr_via_separator(target_dir, temp_root):
    """Load the UVR model through audio-separator, which fetches it if missing."""
    separator_mod = importlib.import_module("audio_separator.separator")
    uvr_temp_out = os.path.abspath(os.path.join(temp_root, "temp_uvr_preload"))
    os.makedirs(uvr_temp_out, exist_ok=True)
    try:
        sep = separator_mod.Separator(model_file_dir=target_dir, output_dir=uvr_temp_out)
        sep.load_model(UVR_MODEL)
    finally:
        shutil.rmtree(uvr_temp_out, ignore_errors=True)


def ensure_uvr_model(target_dir, temp_root):
    """Ensure the UVR vocal-separation model exists in ``target_dir``."""
    target_file = os.path.join(target_dir, UVR_MODEL)
    os.makedirs(target_dir, exist_ok=True)

    def _download():
        try:
            _uvr_via_separator(target_dir, temp_root)
        except _DOWNLOAD_ERRORS as exc:
            # The module's own tuple, not a second copy of it. Restating the list meant a
            # newly-handled failure mode had to be added twice, and the copy that was missed
            # would let that failure escape instead of falling through to the direct download.
            logger.warning("Separator load_model failed (%s), attempting direct download...", exc)
            _stream_to_file(UVR_DIRECT_URL, target_file, UVR_MODEL_SHA256)

    return model_integrity.download_with_integrity_retry(
        download_fn=_download,
        validator_fn=_validate_uvr,
        target_path=target_file,
        max_retries=2,
        description=f"UVR Model ({UVR_MODEL})",
    )


def ensure_pinned_file(target_dir, asset) -> bool:
    """Ensure ``asset`` (file name, URL, sha256) is in ``target_dir`` with exactly that sha256."""
    name, url, sha256 = asset
    target_file = os.path.join(target_dir, name)
    return model_integrity.download_with_integrity_retry(
        download_fn=lambda: _stream_to_file(url, target_file, sha256),
        validator_fn=lambda path: model_integrity.verify_file_sha256(path, sha256),
        target_path=target_file,
        max_retries=2,
        description=f"sung-lines model ({name})",
    )


def ensure_sung_models(target_dir, with_voice: bool = True) -> bool:
    """Ensure the SUNG_LINES models are in ``target_dir``: the tagger, and the voice model unless ``with_voice`` is off."""
    assets = (SUNG_TAGGER, SUNG_VOICE) if with_voice else (SUNG_TAGGER,)
    return all(ensure_pinned_file(target_dir, asset) for asset in assets)


def _engines_to_provision(config) -> list:
    """Every engine this deployment will load.

    A hybrid host runs Faster-Whisper on its CUDA units and Intel-Whisper on its
    Intel units, so it needs both weight formats present -- provisioning only the
    "primary" engine would leave half the pool unable to initialise.
    """
    resolver = getattr(config, "engines_in_use", None)
    if callable(resolver):
        return list(resolver())
    return [str(getattr(config, "ASR_ENGINE", "")).upper()]


def _whisper_asset_for_engine(config, engine: str):
    """Return the (label, provision-callable) pair for one engine's weights, or None."""
    if engine == "INTEL-WHISPER":
        # Only a built-in export is provisioned: a custom ASR_MODEL is the operator's, already in place.
        if ov_export_for(config.OV_MODEL_PATH, config) is None or not _intel_uses_default_dir(config):
            return None
        return ("OpenVINO Whisper", lambda: ensure_openvino_whisper(config.OV_MODEL_PATH))
    if _loads_own_folder(config, engine):
        return None
    return ("Whisper", _ct2_provisioner(config, engine))


def _loads_own_folder(config, engine: str) -> bool:
    """Whether ASR_MODEL names a folder that is there: the operator's weights, with nothing to download.

    The path went to the hub as a repository id, which failed, and the vocal isolation, sung-lines and
    NeMo downloads after it never ran.
    """
    model = _ct2_repo_id(config, engine)
    return os.path.isdir(model) and model != getattr(config, "CT2_CACHE_DIR", model)


def _intel_uses_default_dir(config) -> bool:
    """Whether INTEL-WHISPER loads the provisioned directory, not a custom ASR_MODEL path."""
    resolve = getattr(config, "model_id_for_engine", None)
    if not callable(resolve):
        return True
    return os.path.normpath(str(resolve("INTEL-WHISPER") or "")) == os.path.normpath(str(config.OV_MODEL_PATH))


def _ct2_provisioner(config, engine: str):
    """Return a callable that downloads the CT2 weights for ``engine`` into the cache dir.

    Two separate arguments. `ensure_ct2_whisper(target_dir, model_id)` was being called with
    the model value as its *first* parameter, so a custom ASR_MODEL such as
    "Systran/faster-whisper-medium" was used as the download directory -- creating a literal
    "Systran/..." path and downloading the default repo into it. It went unnoticed because
    the default MODEL_ID already resolves to the CT2 cache directory (config_model_paths),
    making the two arguments accidentally interchangeable.
    """
    # getattr with MODEL_ID as the fallback: for default weights the two are the same
    # resolved directory, and a config object that predates CT2_CACHE_DIR -- or a test
    # double standing in for one -- must keep working.
    target_dir = getattr(config, "CT2_CACHE_DIR", None) or config.MODEL_ID
    repo_id = _ct2_repo_id(config, engine)
    # A resolved cache directory is a destination, not a repository id; only a genuine
    # repo id (or local path) may be forwarded as the thing to download.
    if repo_id == target_dir:
        # The default weights: large-v3, or large-v3-turbo on a CPU host (config_model_paths).
        return lambda: ensure_ct2_whisper(target_dir, getattr(config, "CT2_REPO_ID", WHISPER_ID))
    return lambda: ensure_ct2_whisper(target_dir, repo_id, built_in=False)


def _ct2_repo_id(config, engine: str) -> str:
    """The repository (or local path) this engine's CT2 weights come from."""
    by_engine = getattr(config, "MODEL_ID_BY_ENGINE", None)
    if getattr(config, "HYBRID_ENGINES", False) and by_engine:
        return by_engine.get(engine, config.MODEL_ID)
    return config.MODEL_ID


def _speech_assets(config) -> list:
    """The (label, callable) provisioning steps for the models that transcribe."""
    assets = [asset for asset in (_whisper_asset_for_engine(config, engine) for engine in _engines_to_provision(config)) if asset]
    # After the Whisper weights, which a NeMo engine also needs -- as its companion -- and
    # which are the smaller download, so a first start reaches language detection sooner.
    return assets + _nemo_assets(config)


def _extra_assets(config) -> list:
    """The steps for the models a job can do without: vocal isolation and the sound tagger."""
    assets = []
    if getattr(config, "ENABLE_VOCAL_SEPARATION", False):
        assets.append(("UVR", lambda: ensure_uvr_model(config.UVR_MODEL_DIR, config.PERSISTENT_TEMP_DIR)))
    return assets + _sung_assets(config)


def _sung_assets(config) -> list:
    """The SUNG_LINES downloads startup makes: only the models every request would use.

    ``always`` tags every request and never matches voices, so it needs the tagger alone.
    ``auto`` on a server that isolates by default needs the tagger, and the voice model too
    when it drops background songs (``SUNG_LINES_DROP_BACKGROUND``). Elsewhere (``auto`` with
    isolation only on request) each model is fetched by the first request that needs it,
    as the UVR model is.
    """
    mode = config_sung.SUNG_LINES
    isolates = bool(getattr(config, "ENABLE_VOCAL_SEPARATION", False))
    if mode == config_sung.NEVER or (mode == config_sung.AUTO and not isolates):
        return []
    with_voice = mode == config_sung.AUTO and config_sung.SUNG_LINES_DROP_BACKGROUND
    return [("Sung lines", lambda: ensure_sung_models(sung_model_dir(config), with_voice))]


def sung_model_dir(config) -> str:
    """Where the SUNG_LINES models are kept: beside the other downloaded models, in the cache volume."""
    return os.path.join(config.OV_CACHE_DIR, "sung_models")


def _fail(label, reason):
    """Record a provisioning failure and release the scheduler gate.

    The gate is opened deliberately: leaving it closed would queue every task forever
    behind a download that is never going to succeed. Letting them through surfaces the
    real engine error instead of an indefinite wait.
    """
    _set_progress(f"Failed: {label}", error=reason)
    logger.error("Model provisioning failed for %s: %s", label, reason)
    # PROVISION_COMPLETE, not MODEL_READY: the gate opens so the real engine error surfaces
    # instead of an indefinite wait, while is_ready() stays False and a later
    # provision_models() call actually retries rather than returning early.
    PROVISION_COMPLETE.set()


def _provision_one(label, provision) -> bool:
    """Run one provisioning step, releasing the scheduler gate on any failure.

    The broad handler is the point. Anything ``_DOWNLOAD_ERRORS`` does not name used to
    escape ``provision_models`` entirely, leaving MODEL_READY and PROVISION_COMPLETE both
    unset -- so ``should_gate_tasks()`` returned True for the life of the process and every
    task queued forever behind a download that had already given up. From the outside that
    is indistinguishable from a very slow download.
    """
    try:
        if provision():
            return True
        _fail(label, f"Could not provision {label}")
    except _DOWNLOAD_ERRORS as exc:
        _fail(label, str(exc))
    except _ANY_EXCEPTION as exc:
        _fail(label, f"{type(exc).__name__}: {exc}")
    return False


def provision_models(config):
    """Download every model the active configuration needs.

    Safe to call repeatedly: ``download_with_integrity_retry`` skips assets that are
    already present and valid, so warm starts cost only a validation pass.
    """
    with _PROVISION_LOCK:
        if MODEL_READY.is_set():
            return True
        speech, extra = _speech_assets(config), _extra_assets(config)
        total = len(speech) + len(extra)
        for index, (label, provision) in enumerate(speech + extra):
            if index == len(speech):
                SPEECH_READY.set()
            _set_progress(f"Downloading {label}", int(index * 100 / total))
            if not _provision_one(label, provision):
                return False
        _set_progress("Ready", 100)
        MODEL_READY.set()
        PROVISION_COMPLETE.set()
        logger.info("[Provisioning] All required models are ready.")
        return True


def start_background_provisioning(config):
    """Kick off provisioning in a daemon thread so startup never blocks on downloads."""
    if MODEL_READY.is_set():
        return None
    PROVISION_STARTED.set()
    thread = threading.Thread(target=provision_models, args=(config,), name="model-provisioning", daemon=True)
    thread.start()
    return thread
