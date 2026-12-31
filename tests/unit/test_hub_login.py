"""A saved Hugging Face login that can't be read is passed over (modules/core/hub_login.py)."""

import logging
import os
from pathlib import Path

import pytest

from modules.core import hub_login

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
    read = Path.read_bytes

    def read_bytes(path):
        if path == login:
            raise PermissionError(13, "Permission denied", str(path))
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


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
