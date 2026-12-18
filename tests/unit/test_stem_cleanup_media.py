"""UVR stem lookup and cleanup never reach outside the service's own output folders.

A full-band WAV goes to separation unconverted, so the "source" can be a client's file in a media
folder. Stems are tracked and deleted at request cleanup, so a stem resolved next to the source
would delete a file in that media folder.
"""

from pathlib import Path
from unittest import mock

import pytest

from modules.core import utils
from modules.inference.pipeline import preprocessing
from modules.inference.pipeline.preprocessing import execution


@pytest.fixture(name="media")
def fixture_media(tmp_path, monkeypatch):
    """A media folder with a client file that the full-band shortcut accepts, plus a planted file with a stem's name."""
    media = tmp_path / "media"
    media.mkdir()
    source = media / f"song{utils.FULL_BAND_UVR_SUFFIX}"
    source.write_bytes(b"RIFF")
    planted = media / "song_(Instrumental)_UVR-MDX-NET-Inst_HQ_3.wav"
    planted.write_bytes(b"the user's own file")
    out = tmp_path / "out"
    out.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(preprocessing, "CACHE_DIR", Path(cache))
    monkeypatch.setattr(preprocessing, "_candidate_output_dirs", lambda: [str(cache)])
    sep = mock.MagicMock()
    sep.output_dir = str(out)
    return {"source": str(source), "planted": planted, "sep": sep, "out": out, "cache": cache}


def _resolve(path_value, sep, source):
    return preprocessing.PreprocessingManager._resolve_stem_path(None, path_value, sep, source)


def test_the_source_folder_is_never_a_stem_candidate(media):
    """The stem lookup searches the run's output dir and the service's fallback dirs only."""
    candidates = preprocessing._stem_resolution_candidates(media["sep"])
    assert str(media["planted"].parent) not in candidates


def test_a_stem_named_file_in_the_media_folder_is_not_resolved(media):
    """A file next to the source with the stem's name is never picked; the stem resolves in the service's cache."""
    resolved = _resolve(media["planted"].name, media["sep"], media["source"])
    assert Path(resolved).parent == media["cache"]


def test_cleanup_leaves_the_media_folder_alone(media):
    """Cleaning up the extra stems doesn't track or delete the planted file in the media folder."""
    with mock.patch.object(utils, "track_file") as track, mock.patch.object(utils, "secure_remove") as remove:
        execution.cleanup_extra_stems(_resolve, [media["planted"].name], media["sep"], media["source"], "vocals.wav")
    touched = [c.args[0] for c in track.call_args_list + remove.call_args_list]
    assert all(Path(p).parent != media["planted"].parent for p in touched)
    assert media["planted"].read_bytes() == b"the user's own file"


def test_an_absolute_stem_outside_the_service_folders_is_refused(media):
    """A stem path the separator reports outside the service's folders is refused, not used or deleted."""
    with pytest.raises(preprocessing.StemOutsideServiceFoldersError):
        _resolve(str(media["planted"]), media["sep"], media["source"])


def test_a_refused_stem_falls_back_to_the_unseparated_audio_without_a_cpu_retry():
    """The refusal isn't a device failure: preprocessing returns the original audio and skips the CPU retry."""
    manager = mock.MagicMock()
    error = preprocessing.StemOutsideServiceFoldersError("outside")
    result = preprocessing.PreprocessingManager._handle_preprocess_error(manager, "/media/song.wav", None, error)
    assert result == "/media/song.wav"
    manager._run_cpu_fallback.assert_not_called()
