"""
Model Download and Storage Integrity Verification Utilities.

Provides checksum verification, model structural sanity checks, corruption
detection, and automatic deletion + redownload helpers.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from modules.core import download_lock, model_ownership

logger = logging.getLogger(__name__)

# Minimum expected file sizes to detect empty/truncated model files (in bytes)
MIN_CT2_BIN_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_OPENVINO_BIN_BYTES = 50 * 1024 * 1024  # 50 MB
MIN_ONNX_MODEL_BYTES = 1 * 1024 * 1024  # 1 MB
#: An external-weights file of a NeMo fp32 encoder. The real ones are 2.4-3.3 GB; anything
#: under this is a truncated download.
MIN_ONNX_DATA_BYTES = 100 * 1024 * 1024  # 100 MB

UVR_MDX_HQ3_SHA256 = "317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc"


def compute_file_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest()


def verify_file_sha256(file_path: str | Path, expected_sha256: str) -> bool:
    """Verify that a file exists, is non-empty, and matches the expected SHA-256 hash."""
    path = Path(file_path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        matches = compute_file_sha256(path).lower() == expected_sha256.lower()
        if not matches:
            logger.warning("[Integrity] %s doesn't match its expected sha256.", path)
        return matches
    except OSError as exc:
        logger.warning("[Integrity] Failed to compute hash for %s: %s", path, exc)
        return False


def verify_file_min_size(file_path: str | Path, min_bytes: int = 1) -> bool:
    """Check if file exists and exceeds minimum size in bytes."""
    path = Path(file_path)
    if not path.is_file():
        return False
    try:
        return path.stat().st_size >= min_bytes
    except OSError:
        return False


def _has_ct2_binary(path: Path, min_bin_bytes: int) -> bool:
    return verify_file_min_size(path / "model.bin", min_bin_bytes) or verify_file_min_size(path / "model.safetensors", min_bin_bytes)


def _has_ct2_configs(path: Path) -> bool:
    # Not preprocessor_config.json: faster-whisper loads without it, and Systran's medium and large-v2 don't ship one.
    for name in ("config.json", "tokenizer.json"):
        if not verify_file_min_size(path / name, 1):
            logger.warning("[Integrity] CT2 model directory %s is missing %s.", path, name)
            return False
    return True


def verify_ct2_model_dir(dir_path: str | Path, min_bin_bytes: int = MIN_CT2_BIN_BYTES) -> bool:
    """
    Verify structural and file-size integrity of a CTranslate2 (Faster-Whisper) model directory.
    Requires model.bin (or model.safetensors) and config.json / vocabulary files.
    """
    path = Path(dir_path)
    if not path.is_dir():
        return False
    if not _has_ct2_binary(path, min_bin_bytes):
        logger.warning("[Integrity] CT2 model directory %s is missing valid weights binary.", path)
        return False
    return _has_ct2_configs(path)


def _ov_xml_bin_pair_valid(path: Path, prefix: str, min_bin_bytes: int) -> bool:
    xml_file = path / f"{prefix}.xml"
    bin_file = path / f"{prefix}.bin"
    # verify_file_min_size rather than is_file()/stat(): a dangling symlink or a path on a
    # dismounted volume raises OSError from stat, and this runs during provisioning where
    # the answer wanted is "not valid", not a traceback.
    if not verify_file_min_size(xml_file, 1):
        logger.warning("[Integrity] OpenVINO model missing XML file: %s", xml_file)
        return False
    if not verify_file_min_size(bin_file, min_bin_bytes):
        logger.warning("[Integrity] OpenVINO model missing/truncated BIN file: %s", bin_file)
        return False
    return True


def _ov_auxiliary_assets_valid(path: Path) -> bool:
    aux_pairs = ["openvino_tokenizer", "openvino_detokenizer"]
    for prefix in aux_pairs:
        if not (path / f"{prefix}.xml").is_file() or not verify_file_min_size(path / f"{prefix}.bin", 1):
            logger.warning("[Integrity] OpenVINO model missing tokenizer asset: %s", prefix)
            return False
    if not verify_file_min_size(path / "generation_config.json", 1):
        logger.warning("[Integrity] OpenVINO model missing generation_config.json: %s", path)
        return False
    return True


def verify_openvino_model_dir(dir_path: str | Path, min_bin_bytes: int = MIN_OPENVINO_BIN_BYTES) -> bool:
    """
    Verify structural and file-size integrity of an OpenVINO GenAI Whisper model directory.
    Requires encoder and decoder XML/BIN pairs, tokenizer/detokenizer assets, and generation_config.json.
    """
    path = Path(dir_path)
    if not path.is_dir():
        return False

    encoder_valid = _ov_xml_bin_pair_valid(path, "openvino_encoder_model", min_bin_bytes)
    decoder_valid = _ov_xml_bin_pair_valid(path, "openvino_decoder_model", min_bin_bytes)
    aux_valid = _ov_auxiliary_assets_valid(path)

    return encoder_valid and decoder_valid and aux_valid


def verify_onnx_model_file(
    file_path: str | Path,
    min_bytes: int = MIN_ONNX_MODEL_BYTES,
    expected_sha256: str | None = None,
) -> bool:
    """Verify an ONNX model file exists, meets minimum size, and optionally matches checksum."""
    path = Path(file_path)

    if not verify_file_min_size(path, min_bytes):
        logger.warning("[Integrity] ONNX file missing or too small (%s)", path)
        return False

    if expected_sha256:
        return verify_file_sha256(path, expected_sha256)

    return True


def _min_nemo_file_bytes(name: str) -> int:
    """Smallest plausible size for one file of a NeMo ONNX export, by its kind."""
    if name.endswith(".onnx.data"):
        return MIN_ONNX_DATA_BYTES
    if name.endswith(".onnx"):
        return MIN_ONNX_MODEL_BYTES
    return 1


def verify_nemo_onnx_dir(dir_path: str | Path, required: list[str]) -> bool:
    """Whether every file onnx-asr will open is present and plausibly complete.

    ``required`` comes from nemo_catalog, which knows which files an architecture and
    quantization need. onnx-asr loads offline from an existing directory and raises on the
    first missing file, so a gap found here is a gap the engine would have hit at load.
    """
    path = Path(dir_path)
    missing = [name for name in required if not verify_file_min_size(path / name, _min_nemo_file_bytes(name))]
    if missing:
        logger.warning("[Integrity] NeMo model at %s is missing or has truncated: %s", path, ", ".join(missing))
    return not missing


def purge_corrupted_path(target_path: str | Path, description: str = "asset") -> bool:
    """Remove a corrupted file or directory that this server downloaded itself.

    Anything else stays as it is, whatever the caller thinks of it: only its owner can say if there is another copy.
    """
    path = Path(target_path)
    if not path.exists():
        return True

    try:
        if not model_ownership.is_own_download(path):
            logger.error(
                "[Integrity] %s at %s is damaged or incomplete (the lines above say what is wrong), but this server didn't download it, "
                "so it stays as it is. Repair it or remove it yourself.",
                description,
                path,
            )
            return False
        logger.warning("[Integrity] Purging corrupted %s at %s...", description, path)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        logger.info("[Integrity] Successfully removed corrupted %s: %s", description, path)
        return True
    except OSError as exc:
        logger.exception("[Integrity] Failed to remove corrupted %s at %s: %s", description, path, exc)
        return False


def _execute_download_attempt(
    download_fn: Callable[[], Any],
    validator_fn: Callable[[str | Path], bool],
    target_path: str | Path,
    description: str,
    *,
    attempt: int,
    max_retries: int,
) -> bool:
    logger.info("[Integrity] Attempt %d/%d: downloading/loading %s...", attempt, max_retries, description)
    try:
        download_fn()
        if validator_fn(target_path):
            logger.info("[Integrity] Validation succeeded for %s on attempt %d.", description, attempt)
            return True
        logger.warning("[Integrity] Validation failed for %s after attempt %d.", description, attempt)
    except (RuntimeError, ValueError, OSError, ImportError, TypeError, KeyError) as exc:
        logger.warning("[Integrity] Download error for %s on attempt %d: %s", description, attempt, exc)

    purge_corrupted_path(target_path, description)
    return False


def _is_intact(path: Path, validator_fn: Callable[[str | Path], bool], description: str) -> bool:
    if not path.exists() or not validator_fn(path):
        return False
    logger.info("[Integrity] %s already exists and passed integrity verification.", description)
    return True


def _existing_asset(path: Path, validator_fn: Callable[[str | Path], bool], description: str) -> bool | None:
    """True for a valid asset, False for a damaged one that isn't the server's to replace, None when a download is due."""
    if _is_intact(path, validator_fn, description):
        return True
    if not path.exists():
        return None
    logger.warning("[Integrity] Existing %s failed integrity check.", description)
    own = model_ownership.is_own_download(path)
    purge_corrupted_path(path, description)
    return None if own else False


def download_with_integrity_retry(
    download_fn: Callable[[], Any],
    validator_fn: Callable[[str | Path], bool],
    target_path: str | Path,
    max_retries: int = 2,
    description: str = "model",
) -> bool:
    """
    Execute a download function with automatic validation, corruption purge, and retry.

    Note: `max_retries` represents the total number of download and validation attempts
    (e.g., `max_retries=2` executes up to two total attempts).
    """

    path = Path(target_path)
    if _is_intact(path, validator_fn, description):
        return True
    with download_lock.held(path):
        existing = _existing_asset(path, validator_fn, description)
        if existing is not None:
            return existing

        for attempt in range(1, max_retries + 1):
            if _execute_download_attempt(download_fn, validator_fn, target_path, description, attempt=attempt, max_retries=max_retries):
                return True

    logger.error("[Integrity] All %d download/validation attempts failed for %s.", max_retries, description)
    return False
