"""Caller-supplied paths (local_path, video_file) reach the operator's media roots only.

The service's own directories (persistent data, model cache, state, logs, the temp
directories, the working directory) are never readable through such a path, even when an
approved root contains them, and a symlink from a media root into them is refused too. Uploads
the service materializes itself are trusted by type and don't go through this check.
"""

import os
import re
import tempfile

import pytest

from modules.api.support import source_resolution
from modules.api.support.local_path import get_approved_roots, is_path_approved
from modules.api.support.request_utils import MaterializedUploadPath
from modules.core import config, config_paths


def _file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + b"\x00" * 40)
    return str(path)


@pytest.fixture(name="layout")
def fixture_layout(tmp_path, monkeypatch):
    """A media root and the service's own directories, all under one approved parent."""
    own = {
        "PERSISTENT_DIR": tmp_path / "app" / "data",
        "PERSISTENT_TEMP_DIR": tmp_path / "app" / "model_cache" / "temp",
        "OV_CACHE_DIR": tmp_path / "app" / "model_cache",
        "STATE_DIR": tmp_path / "app" / "data" / "state",
        "LOG_DIR": tmp_path / "app" / "logs",
        "TEMP_DIR": tmp_path / "run" / "whisper",
    }
    for name, path in own.items():
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config, name, str(path))
    (tmp_path / "movies").mkdir()
    # The broadest root an operator could give: the parent of everything above.
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path)])
    return tmp_path, own


def test_media_path_is_accepted(layout):
    """A file on a media root resolves."""
    root, _ = layout
    movie = _file(root / "movies" / "Movie (2024).mkv")
    assert source_resolution.resolve_local_path(movie) == os.path.realpath(movie)


@pytest.mark.parametrize("own_dir", ["PERSISTENT_DIR", "PERSISTENT_TEMP_DIR", "OV_CACHE_DIR", "STATE_DIR", "LOG_DIR", "TEMP_DIR"])
def test_path_under_a_service_directory_is_refused(layout, own_dir):
    """A file in any of the service's own directories is refused, though an approved root contains it."""
    _, own = layout
    target = _file(own[own_dir] / "upload_0123.wav")
    assert source_resolution.resolve_local_path(target) is None


def test_path_under_the_working_directory_is_refused(layout, monkeypatch):
    """The working directory (the app's code) is refused."""
    root, _ = layout
    app = root / "app"
    monkeypatch.chdir(app)
    target = _file(app / "modules" / "something.wav")
    assert source_resolution.resolve_local_path(target) is None


def test_tmp_whisper_is_refused_even_inside_an_approved_root(monkeypatch):
    """The image's default temp directory is refused even when the whole filesystem is approved."""
    monkeypatch.setattr(config, "APPROVED_ROOTS", ["/"])
    assert not is_path_approved(os.path.join(os.path.realpath(tempfile.gettempdir()), "whisper", "upload_0123.wav"), get_approved_roots())


def test_symlink_from_media_into_a_service_directory_is_refused(layout):
    """A symlink on a media root that points into the service's data is refused on its resolved path."""
    root, own = layout
    secret = _file(own["PERSISTENT_DIR"] / "history.json")
    link = root / "movies" / "Totally A Movie.mkv"
    link.symlink_to(secret)
    assert source_resolution.resolve_local_path(str(link)) is None


@pytest.mark.parametrize("name", ["list.m3u8", "LIST.M3U", "Totally A Movie.mkv"])
def test_a_playlist_in_a_media_folder_is_refused(layout, name):
    """FFmpeg would read the files it names, and those can lie anywhere. The last one is a link to a playlist."""
    root, _ = layout
    playlist = root / "movies" / name
    if name.endswith(".mkv"):
        playlist.symlink_to(_file(root / "movies" / "real.m3u8"))
    else:
        _file(playlist)
    assert source_resolution.resolve_local_path(str(playlist)) is None


def test_the_answer_for_a_playlist_says_so(layout):
    """Not that the volume isn't mounted, which would send the user looking in the wrong place."""
    root, _ = layout
    playlist = _file(root / "movies" / "list.m3u8")
    with pytest.raises(ValueError, match="playlists aren't read.*Send the video or audio file itself"):
        source_resolution.prepare_source_path(local_path=f'"{playlist}"')


def test_approved_roots_are_only_the_operators(monkeypatch, tmp_path):
    """The approved roots are the operator's, with none of the service's directories added."""
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path / "movies")])
    assert get_approved_roots() == [str(tmp_path / "movies")]


def test_a_film_in_a_healthy_folder_asks_no_other_folder(tmp_path, monkeypatch):
    """A folder that hangs, first in the list, isn't touched for a film in another one."""
    movie = _file(tmp_path / "disk" / "film.mkv")
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(tmp_path / "nas"), str(tmp_path / "disk")])
    asked, lstat = [], os.lstat
    monkeypatch.setattr(os, "lstat", lambda path, *args, **kwargs: (asked.append(os.fsdecode(path)), lstat(path, *args, **kwargs))[1])
    assert source_resolution.resolve_local_path(movie) == os.path.realpath(movie)
    assert asked and not [path for path in asked if path.startswith(str(tmp_path / "nas"))]


@pytest.mark.parametrize("name", ["link", "disk/", "disk/../disk", "link/../disk"])
def test_a_root_may_be_written_in_any_way(tmp_path, monkeypatch, name):
    """A root that is a link, ends in a slash or has ".." in it approves the films of the folder it leads to, and no others."""
    movie, other = _file(tmp_path / "disk" / "film.mkv"), _file(tmp_path / "disk2" / "film.mkv")
    (tmp_path / "link").symlink_to(tmp_path / "disk")
    monkeypatch.setattr(config, "APPROVED_ROOTS", [f"{tmp_path}/{name}"])
    assert source_resolution.resolve_local_path(movie) == os.path.realpath(movie)
    assert source_resolution.resolve_local_path(other) is None


@pytest.mark.parametrize("path", ["disk/../secret.wav", "disk/link.wav", "disk/out/secret.wav"])
def test_no_way_out_of_a_root(tmp_path, monkeypatch, path):
    """A path that begins with the root's name but leads out of it, by ".." or a link, is refused. So is all under an empty root."""
    secret = _file(tmp_path / "secret.wav")
    (tmp_path / "disk").mkdir()
    (tmp_path / "disk" / "link.wav").symlink_to(secret)
    (tmp_path / "disk" / "out").symlink_to(tmp_path)
    for roots in ([str(tmp_path / "disk")], [""]):
        monkeypatch.setattr(config, "APPROVED_ROOTS", roots)
        assert source_resolution.resolve_local_path(f"{tmp_path}/{path}") is None


def test_a_materialized_upload_without_a_client_filename_is_still_trusted(layout):
    """An upload the service saved itself is trusted by type, even with no client filename."""
    _, own = layout
    upload = MaterializedUploadPath(_file(own["TEMP_DIR"] / "upload_abc.wav"))  # original_filename stays None
    resolved = source_resolution._resolve_pre_materialized_upload(upload, None)
    assert resolved is not None and resolved[0] == os.path.realpath(upload)


def test_a_plain_string_audio_file_in_a_service_directory_is_refused(layout):
    """A caller's plain string audio_file goes through the caller-path check."""
    _, own = layout
    target = _file(own["TEMP_DIR"] / "upload_abc.wav")
    assert source_resolution._resolve_pre_materialized_upload(target, None) is None


def test_auto_approval_leaves_out_the_services_own_mounts(monkeypatch):
    """Bind mounts of the service's own directories aren't auto-approved."""
    monkeypatch.delenv("WHISPER_AUTO_APPROVE_MOUNTS", raising=False)
    monkeypatch.setattr(
        config_paths, "get_custom_mount_points", lambda: ["/movies", "/tv", "/app/data", "/app/model_cache", "/app/model_cache/temp"]
    )
    roots = config_paths._auto_approved_mount_roots(["/app/data", "/app/model_cache"])
    assert roots == ["/movies", "/tv"]


def test_the_preprocessing_fallback_under_system_temp_is_refused(monkeypatch):
    """The preprocessing cache's fallback under the system temp is refused even when the whole filesystem is approved."""
    monkeypatch.setattr(config, "APPROVED_ROOTS", ["/"])
    path = os.path.join(os.path.realpath(tempfile.gettempdir()), "preprocessing", "chunk_0001.wav")
    assert not is_path_approved(path, get_approved_roots())


def test_a_broad_approved_root_logs_a_warning(tmp_path, caplog):
    """An approved root that contains service folders ("/", or a parent of the data dir) is warned about at startup."""
    data = tmp_path / "app" / "data"
    movies = tmp_path / "movies"
    with caplog.at_level("WARNING"):
        warned = config_paths.warn_broad_roots(["/", str(tmp_path), str(movies)], [str(data)])
    assert warned == ["/", str(tmp_path)]
    assert "consider a narrower root" in caplog.text
    assert str(movies) not in warned


_PATH_SETTING = re.compile(r"(_DIR|_ROOT|_FALLBACK|_CACHE|_BAKED|_LEGACY)$")


def _service_path_settings():
    """Every path setting the service keeps its own data under, from config and its runtime dirs."""
    found = {}
    for name in dir(config):
        value = getattr(config, name)
        if _PATH_SETTING.search(name) and isinstance(value, str) and value.startswith(("/", "./")):
            found[name] = value
    for name, value in config_paths.resolve_runtime_dirs().items():
        if isinstance(value, str) and value.startswith(("/", "./")):
            found[f"resolve_runtime_dirs()[{name}]"] = value
    return found


def test_every_service_path_setting_is_refused(monkeypatch):
    """A new service folder can't be missed: each path setting in config is refused under a root of "/"."""
    monkeypatch.setattr(config, "APPROVED_ROOTS", ["/"])
    settings = _service_path_settings()
    assert len(settings) >= 8, settings
    allowed = {
        name: value
        for name, value in settings.items()
        if is_path_approved(os.path.join(os.path.realpath(value), "probe.wav"), get_approved_roots())
    }
    assert not allowed, f"service folders a client path could name: {allowed}"
