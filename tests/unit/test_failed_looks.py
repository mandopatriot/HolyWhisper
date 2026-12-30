"""A folder that fails while the server looks at a film before the conversion: that isn't "nothing special about this film".

What ffprobe and ffmpeg write here is 9.0.3's own, for films whose reads fail and for broken ones.
"""

import errno
import json
import os
import shutil
from unittest import mock

import pytest

from modules.api.support import request_utils as routes_utils
from modules.core import center_channel, process_exec, source_read, utils

_ENGLISH_AND_GERMAN = json.dumps({"streams": [{"index": 1, "tags": {"language": "eng"}}, {"index": 2, "tags": {"language": "ger"}}]})
_GOOD = process_exec.CommandResult(0, _ENGLISH_AND_GERMAN, "")
#: A look that gets no answer from the folder, however long it waits.
_SILENT = float("inf")
#: An mp4 whose index can't be read says the same as one that is cut off.
_INDEX = "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x579c56fa8d00] moov atom not found\nfilm.mkv: Invalid data found when processing input"


@pytest.fixture(name="film")
def _film(tmp_path):
    """A film in an approved folder."""
    path = tmp_path / "film.mkv"
    path.write_bytes(b"film")
    return path


def _kind(command):
    """Which look at the film this is."""
    if "-read_intervals" in command:
        return "tracks"
    if command[0] == "ffmpeg":
        return "window"
    return "length" if "format=duration" in command else "layout"


def _looks(**answers):
    """The looks at the film. Each kind gets its answers in turn, the last one again and again.

    A text is what a failed one writes, a number how many seconds it needs until the tracks are there.
    """
    answers = {"length": [process_exec.CommandResult(0, "660.0", "")], **answers}
    real = process_exec.run_capture

    def run(command, timeout=None, *, check=False):
        if "-layouts" in command:
            return real(command, timeout=timeout, check=check)
        waiting = answers[_kind(command)]
        result = waiting.pop(0) if len(waiting) > 1 else waiting[0]
        if isinstance(result, (int, float)):  # it needs this many seconds
            if result > timeout:
                raise process_exec.CommandTimeoutError(f"Command timed out after {timeout}s")
            result = _GOOD
        if isinstance(result, str):
            result = process_exec.CommandResult(1, "{\n\n}", result)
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
        _looks(tracks=[words or f"{film}: {os.strerror(code)}"]),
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
    with _looks(tracks=[_INDEX, _GOOD]):
        assert utils.get_stream_alignment_directives(str(film), "de") == (2, None)


def test_a_folder_that_stays_silent_during_the_track_probe_fails_the_job(client, film):
    """It gives no error, it just doesn't answer: a 503 too. The film isn't opened in this process, that could hang without end."""
    with (
        mock.patch("modules.api.support.source_resolution.get_approved_roots", return_value=[str(film.parent)]),
        mock.patch("modules.api.routes.asr.model_manager.is_engine_initialized", return_value=True),
        mock.patch("modules.api.routes.asr.model_manager.run_transcription") as model,
        mock.patch("modules.core.utils.convert_to_wav") as conversion,
        _looks(tracks=[_SILENT]),
        mock.patch.object(source_read, "open", create=True) as opening,
    ):
        response = client.post(f"/asr?language=de&local_path={film}")
    assert response.status_code == 503
    assert response.json() == {"error": "The film couldn't be read in time: its folder or this server is too slow right now"}
    for never in (opening, conversion, model):
        never.assert_not_called()


@pytest.mark.parametrize("seconds", [15, 30])
def test_a_film_that_is_always_slow_still_gives_the_right_track(film, seconds):
    """A cloud drive, or a server at its limit: every look takes this long. The second one waits for it."""
    with _looks(tracks=[seconds]) as looks:
        assert utils.get_stream_alignment_directives(str(film), "de") == (2, None)
    assert [call.kwargs["timeout"] for call in looks.call_args_list if _kind(call.args[0]) == "tracks"] == [10, 30]


@pytest.mark.parametrize("first", [_INDEX, _SILENT])
def test_a_folder_is_only_given_up_when_the_second_look_is_silent(film, first):
    """A disk that wakes up answers the second one. After a failed look, a silent one is the folder's too."""
    with _looks(tracks=[_SILENT, _GOOD]):
        assert utils.get_stream_alignment_directives(str(film), "de") == (2, None)
    with _looks(tracks=[first, _SILENT]), pytest.raises(source_read.SlowReadError):
        utils.get_stream_alignment_directives(str(film), "de")


@pytest.mark.parametrize("words", [_INDEX, "film.mkv: Input/output error"])
def test_a_broken_film_goes_on_as_before(film, words):
    """Its folder answers. An mkv cut off in its first bytes gives "Input/output error" too."""
    with _looks(tracks=[words]):
        assert utils.get_stream_alignment_directives(str(film), "de") == (None, None)


@pytest.mark.parametrize("code", [errno.EACCES, errno.ENOENT])
def test_a_film_nobody_may_read_or_that_is_gone_goes_on_as_before(film, code):
    """That isn't a folder that fails."""
    words = f"{film}: {os.strerror(code)}"
    with _looks(tracks=[words]), _opening(code):
        assert utils.get_stream_alignment_directives(str(film), "de") == (None, None)


_STALE = os.strerror(errno.ESTALE)
_SURROUND = process_exec.CommandResult(0, "1,6,5.1(side),1", "")
_FFMPEG_CANT_OPEN = f"[in#0 @ 0x55d1a2c3e600] Error opening input: {_STALE}\nError opening input file film.mkv."
_needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg for its list of layouts")


def _window(centre, *lines):
    """ffmpeg's levels for a window with loud fronts and the ``centre`` at this many dB, after ``lines``."""
    levels = [f"[Parsed_astats_0 @ 0x6130e8a3b2c0] RMS level dB: {level}" for level in (-20, -20, centre, -90, -30, -30)]
    return process_exec.CommandResult(0, "", "\n".join([*lines, *levels]))


#: ffmpeg exits with 0 and gives the levels up to the failed read.
_BROKEN_OFF = _window(-22, f"[in#0/matroska,webm @ 0x6019b47bac80] Error during demuxing: {_STALE}")


@_needs_ffmpeg
@pytest.mark.parametrize(
    "looks",
    [
        {"layout": [f"film.mkv: {_STALE}"]},
        {"layout": [_SURROUND], "length": [f"film.mkv: {_STALE}"]},
        {"layout": [_SURROUND], "window": [_FFMPEG_CANT_OPEN]},
        {"layout": [_SURROUND], "window": [_BROKEN_OFF]},
    ],
)
def test_a_folder_that_fails_during_the_look_for_the_centre_fails_the_job(film, looks):
    """At the layout, the length or a window: the conversion's 503, and no conversion with the wrong mix."""
    with _looks(**looks), _opening(errno.ESTALE), mock.patch.object(process_exec, "run_stream") as conversion:
        assert routes_utils.get_clean_wav_or_error(str(film)) == (None, source_read.SourceReadError.ANSWER)
    conversion.assert_not_called()


@_needs_ffmpeg
def test_a_read_that_works_again_gives_the_right_mix(film):
    """One failed read at the layout and in a window, or at the length of a film with an empty centre."""
    with _looks(layout=[_INDEX, _SURROUND], window=[_BROKEN_OFF, _window(-22)]):
        assert center_channel.plan(str(film)) == (center_channel.PAN_FILTER, 1)
    works = process_exec.CommandResult(0, "660.0", "")
    with _looks(layout=[_SURROUND], length=[_INDEX, works], window=[_window(-90)]):
        assert center_channel.plan(str(film)) == (None, None)


@_needs_ffmpeg
def test_a_broken_film_keeps_its_mix(film):
    """Its folder answers: no layout means the downmix, and a window that can't be read counts as live, as before."""
    with _looks(layout=["film.mkv: Input/output error"]):
        assert center_channel.plan(str(film)) == (None, None)
    with _looks(layout=[_SURROUND], window=["Invalid data found when processing input"]):
        assert center_channel.plan(str(film)) == (center_channel.PAN_FILTER, 1)


@_needs_ffmpeg
def test_a_slow_look_for_the_centre_keeps_the_mix(film):
    """It's about how the film sounds, not about its track. Out of time it isn't done again and is no error, for an upload too."""
    with _looks(layout=[_SILENT]) as looks:
        assert center_channel.plan(str(film)) == (None, None)
    assert looks.call_count == 1
    with _looks(layout=[_SURROUND], window=[_SILENT]) as looks:
        assert center_channel.plan(str(film)) == (center_channel.PAN_FILTER, 1)
    assert [_kind(call.args[0]) for call in looks.call_args_list].count("window") == 6
