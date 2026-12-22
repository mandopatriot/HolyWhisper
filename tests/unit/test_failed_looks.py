"""A folder that fails while the server looks at a film before the conversion: that isn't "nothing special about this film".

What ffprobe writes here is ffprobe 9.0.3's own, for films whose reads fail and for broken ones.
"""

import errno
import json
import os
from unittest import mock

import pytest

from modules.core import process_exec, source_read, utils

_ENGLISH_AND_GERMAN = json.dumps({"streams": [{"index": 1, "tags": {"language": "eng"}}, {"index": 2, "tags": {"language": "ger"}}]})
_GOOD = process_exec.CommandResult(0, _ENGLISH_AND_GERMAN, "")
#: An mp4 whose index can't be read says the same as one that is cut off.
_INDEX = "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x579c56fa8d00] moov atom not found\nfilm.mkv: Invalid data found when processing input"


@pytest.fixture(name="film")
def _film(tmp_path):
    """A film in an approved folder."""
    path = tmp_path / "film.mkv"
    path.write_bytes(b"film")
    return path


def _ffprobe(*answers):
    """ffprobe giving ``answers`` one after the other; a text is what it writes when it fails. The film's length works."""
    results = [process_exec.CommandResult(1, "{\n\n}", answer) if isinstance(answer, str) else answer for answer in answers]

    def run(command, timeout=None, *, check=False):
        assert command[0] == "ffprobe" and timeout
        if "format=duration" in command:
            return process_exec.CommandResult(0, "180.0", "")
        result = results.pop(0)
        if check and result.returncode:
            raise process_exec.CommandExecutionError(command, result.returncode, result.stderr)
        return result

    return mock.patch.object(process_exec, "run_capture", side_effect=run)


def _opening(code):
    """Opening the film gives this error."""
    return mock.patch.object(source_read, "open", create=True, side_effect=OSError(code, os.strerror(code)))


@pytest.mark.parametrize("words", [None, _INDEX])
@pytest.mark.parametrize("code", [errno.EIO, errno.ESTALE, errno.ETIMEDOUT])
def test_a_folder_that_fails_during_the_track_probe_fails_the_job(client, film, caplog, code, words):
    """The client gets the conversion's 503. The film's default track would be the wrong one."""
    with (
        mock.patch("modules.api.support.source_resolution.get_approved_roots", return_value=[str(film.parent)]),
        mock.patch("modules.api.routes.asr.model_manager.is_engine_initialized", return_value=True),
        mock.patch("modules.api.routes.asr.model_manager.run_transcription") as model,
        mock.patch("modules.core.utils.convert_to_wav") as conversion,
        _ffprobe(words or f"{film}: {os.strerror(code)}"),
        _opening(code),
    ):
        response = client.post(f"/asr?language=de&local_path={film}")
    assert response.status_code == 503
    assert response.json() == {"error": "The film couldn't be read to its end: its folder gave a read error"}
    assert os.strerror(code) in caplog.text
    conversion.assert_not_called()
    model.assert_not_called()


def test_a_read_that_works_again_gives_the_right_track(film):
    """One failed read, and the folder is back: the second look finds the German track."""
    with _ffprobe(_INDEX, _GOOD):
        assert utils.get_stream_alignment_directives(str(film), "de") == (2, None)


@pytest.mark.parametrize("words", [_INDEX, "film.mkv: Input/output error"])
def test_a_broken_film_goes_on_as_before(film, words):
    """Its folder answers. An mkv cut off in its first bytes gives "Input/output error" too."""
    with _ffprobe(words, words):
        assert utils.get_stream_alignment_directives(str(film), "de") == (None, None)


@pytest.mark.parametrize("code", [errno.EACCES, errno.ENOENT])
def test_a_film_nobody_may_read_or_that_is_gone_goes_on_as_before(film, code):
    """That isn't a folder that fails."""
    words = f"{film}: {os.strerror(code)}"
    with _ffprobe(words, words), _opening(code):
        assert utils.get_stream_alignment_directives(str(film), "de") == (None, None)
