"""A saved Hugging Face login that can't be read is passed over (modules/core/hub_login.py)."""

import logging
import os
from pathlib import Path

import pytest

from modules.core import bootstrap, hub_login

_SETTINGS = ("HF_TOKEN", "HF_TOKEN_PATH", "HF_HOME", "XDG_CACHE_HOME")


@pytest.fixture(autouse=True)
def fixture_no_settings(monkeypatch, tmp_path):
    """Nothing of this machine's own login. What a test's code sets is taken back too."""
    for name in _SETTINGS:
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture(name="skip")
def fixture_skip(caplog):
    """Run it and get the lines in the log."""

    def skip():
        with caplog.at_level(logging.WARNING):
            hub_login.skip_unreadable(logging.getLogger("test_hub_login"))
        return [record.getMessage() for record in caplog.records]

    return skip


def _unreadable(monkeypatch, login):
    """The file is there, and only its owner may open it. The tests can run as root, who may open anything."""
    read = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == login:
            raise PermissionError(13, "Permission denied", str(path))
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.parametrize(
    ("setting", "file"),
    [
        ("HF_HOME=~/cache", "cache/token"),
        ("HF_TOKEN_PATH=~/mine", "mine"),
        ("XDG_CACHE_HOME=~/xdg", "xdg/huggingface/token"),
        ("HF_HOME=", ".cache/huggingface/token"),
    ],
)
def test_a_login_that_cant_be_read_is_passed_over(monkeypatch, tmp_path, skip, setting, file):
    """Wherever the library would look for it. The log names the file."""
    monkeypatch.setenv(*setting.split("="))
    _unreadable(monkeypatch, tmp_path / file)
    [line] = skip()
    assert str(tmp_path / file) in line
    assert os.environ["HF_TOKEN_PATH"] == os.devnull


def test_a_folder_in_its_place_is_passed_over_too(monkeypatch, tmp_path, skip):
    """The library copes with a missing file only."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    (tmp_path / "token").mkdir()
    assert len(skip()) == 1
    assert os.environ["HF_TOKEN_PATH"] == os.devnull


def test_a_damaged_login_is_passed_over_too(monkeypatch, tmp_path, skip):
    """The library reads it as text. Its bytes don't get into the log. A blank HF_TOKEN is none."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", " ")
    (tmp_path / "token").write_bytes(b"hf_made_up\xff")
    [line] = skip()
    assert "hf_made_up" not in line
    assert os.environ["HF_TOKEN_PATH"] == os.devnull


def test_the_server_looks_before_it_loads_anything(monkeypatch):
    """The library reads the settings when it's first imported, and the hardware check imports others that may bring it."""
    done = []
    monkeypatch.setattr(hub_login, "skip_unreadable", lambda _logger: done.append("login"))
    for name in ("_detect_intel_hardware", "_detect_nvidia_hardware"):
        monkeypatch.setattr(bootstrap, name, lambda *_args: done.append("hardware"))
    monkeypatch.setattr(bootstrap, "_activate_target_library", lambda *_args: None)
    bootstrap.initialize_hardware_path()
    assert done == ["login", "hardware", "hardware"]


@pytest.mark.parametrize("there", [True, False])
def test_a_good_login_and_none_at_all_stay_as_they_are(monkeypatch, tmp_path, skip, there):
    """Nothing is set and nothing said, and the login never gets into the log."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    if there:
        (tmp_path / "token").write_text("hf_made_up", encoding="utf-8")
    assert not skip()
    assert not os.environ["HF_TOKEN_PATH"]


def test_with_hf_token_the_file_doesnt_matter(monkeypatch, tmp_path, skip):
    """The library takes the setting first."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_made_up")
    _unreadable(monkeypatch, tmp_path / "token")
    assert not skip()


def test_the_library_finds_no_login_in_the_empty_file(monkeypatch):
    """The real one: no token and no error."""
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", os.devnull)
    monkeypatch.delenv("HF_TOKEN")
    assert pytest.importorskip("huggingface_hub").get_token() is None
