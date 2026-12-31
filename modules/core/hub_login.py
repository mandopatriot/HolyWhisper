"""A saved Hugging Face login that this service can't read doesn't stop the model downloads.

huggingface_hub reads the login's file before every download and copes with a missing one, not with one it may not open, such
as one that root made in the container. Every download then failed. The built-in models don't need a login.
"""

import os
from pathlib import Path


def skip_unreadable(boot_logger) -> None:
    """Before the library's first import, as it reads these settings then: point it to an empty file instead. The login's file stays."""
    if os.environ.get("HF_TOKEN", "").strip():
        return  # it goes first, and the file isn't read
    login = _login_file()
    try:
        login.read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    except (OSError, ValueError) as exc:
        os.environ["HF_TOKEN_PATH"] = os.devnull
        boot_logger.warning("The Hugging Face login in %s can't be read, so downloads go on without it: %s", login, exc)


def _login_file() -> Path:
    """Where huggingface_hub looks."""
    cache = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    home = os.environ.get("HF_HOME") or os.path.join(cache, "huggingface")
    return Path(os.path.expandvars(os.path.expanduser(os.environ.get("HF_TOKEN_PATH") or os.path.join(home, "token"))))
