"""temp_sweep: leftover tmp*.wav files are removed at startup, recent ones and other files kept."""

import logging
import os

from modules.core import temp_sweep


def _file(path, size, age_sec, now):
    path.write_bytes(b"\0" * size)
    os.utime(path, (now - age_sec, now - age_sec))
    return path


def test_old_temp_wavs_go_and_recent_or_other_files_stay(tmp_path, caplog):
    now = 1_800_000_000.0
    old = _file(tmp_path / "tmpabc123.wav", 1000, 7 * 3600, now)
    recent = _file(tmp_path / "tmpdef456.wav", 1000, 3600, now)
    other = _file(tmp_path / "model.bin", 1000, 9 * 3600, now)
    stem = _file(tmp_path / "vocals.wav", 1000, 9 * 3600, now)
    with caplog.at_level(logging.INFO, logger=temp_sweep.__name__):
        assert temp_sweep.sweep([str(tmp_path)], now=now) == (1, 1000)
    assert not old.exists() and recent.exists() and other.exists() and stem.exists()
    assert "Removed 1 leftover temp WAV file(s), 0.0 MB, older than 6 h." in caplog.text


def test_subdirectories_are_left_alone(tmp_path):
    now = 1_800_000_000.0
    sub = tmp_path / "preprocessing"
    sub.mkdir()
    nested = _file(sub / "tmpzzz.wav", 10, 9 * 3600, now)
    assert temp_sweep.sweep([str(tmp_path)], now=now) == (0, 0)
    assert nested.exists()


def test_the_same_directory_twice_or_missing_directories_are_fine(tmp_path):
    now = 1_800_000_000.0
    _file(tmp_path / "tmp1.wav", 5, 9 * 3600, now)
    assert temp_sweep.sweep([str(tmp_path), str(tmp_path) + "/", "", str(tmp_path / "missing")], now=now) == (1, 5)


def test_nothing_to_remove_logs_nothing(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=temp_sweep.__name__):
        assert temp_sweep.sweep([str(tmp_path)]) == (0, 0)
    assert "leftover" not in caplog.text
