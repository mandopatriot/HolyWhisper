"""Which model files and folders this server downloaded itself, and so may delete when they are damaged.

A folder in ASR_MODEL, one behind a link, and one somebody made in the cache can be the only copy there is.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from modules.core import config_model_paths, nemo_catalog

#: The folders the server downloads weights into, as path parts below OV_CACHE_DIR.
_OWN_FOLDERS = {(name,) for name in config_model_paths.WHISPER_CACHE_SUBDIRS} | {("nemo", name) for name in nemo_catalog.CATALOG}


def is_own_download(target_path: str | Path) -> bool:
    """Whether ``target_path`` is one of this server's own downloads in OV_CACHE_DIR.

    By the full path with every link resolved, so a relative path is found and a link never leads outside.
    """
    real, cache = Path(target_path).resolve(), Path(str(_module("config").OV_CACHE_DIR)).resolve()
    if not real.is_relative_to(cache):
        return False
    parts = real.relative_to(cache).parts
    if real.is_dir():
        return _is_hub_snapshot(real, parts) or (parts in _OWN_FOLDERS and _was_downloaded(real))
    return parts in _own_files()


def _module(name: str):
    """A core module, looked up when it's needed: model_provisioning imports model_integrity, which imports this module."""
    return sys.modules.get(f"modules.core.{name}") or importlib.import_module(f"modules.core.{name}")


def _own_files() -> set[tuple[str, ...]]:
    """The single model files the server downloads, as path parts below OV_CACHE_DIR."""
    provisioning = _module("model_provisioning")
    sung = {("sung_models", asset[0]) for asset in (provisioning.SUNG_TAGGER, provisioning.SUNG_VOICE)}
    return {("preprocessing_models", provisioning.UVR_MODEL)} | sung


def _is_hub_snapshot(folder: Path, parts: tuple[str, ...]) -> bool:
    """``models--<owner>--<name>/snapshots/<revision>``: what faster-whisper downloads for a repository in ASR_MODEL.

    The hub keeps the weights in ``blobs`` and only links to them here, so deleting one costs nobody a file. A folder
    with a real file in it was made by hand.
    """
    shaped = len(parts) == 3 and parts[0].startswith("models--") and parts[1] == "snapshots"
    return shaped and all(entry.is_symlink() for entry in folder.iterdir())


def _was_downloaded(folder: Path) -> bool:
    """Whether a download made ``folder``: huggingface_hub keeps its records in ``.cache/huggingface`` there. An empty one counts too."""
    return (folder / ".cache" / "huggingface").is_dir() or not any(folder.iterdir())
