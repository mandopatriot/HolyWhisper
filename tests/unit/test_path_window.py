"""The checks on a requested window of a library file (start_ms, end_ms, audio_stream)."""

import pytest

from modules.api.support import path_window
from modules.api.support.client_errors import ClientError
from modules.api.support.path_window import PathWindow

FILM = "/media/Film.mkv"
QUARTER_HOUR = 15 * 60 * 1000


def _query(**params):
    return {"local_path": FILM, **params}


@pytest.mark.parametrize("params", [{}, {"language": "en"}, {"audio_stream": "1"}])
def test_a_request_without_times_asks_for_no_window(params):
    """Neither start_ms nor end_ms means no window, with or without a path, and audio_stream alone changes nothing."""
    assert path_window.from_query(params) is None
    assert path_window.from_query(_query(**params)) is None


def test_a_window_is_read_from_the_query():
    """The three numbers arrive as asked."""
    assert path_window.from_query(_query(start_ms="1500", end_ms="91500", audio_stream="2")) == PathWindow(1500, 91500, 2)


def test_the_first_audio_track_is_the_default():
    """A window that names no track means the first one."""
    assert path_window.from_query(_query(start_ms="0", end_ms="1")) == PathWindow(0, 1, 0)


@pytest.mark.parametrize("name", ["start_ms", "end_ms", "audio_stream"])
@pytest.mark.parametrize("value", ["", " ", "-1", "+1", "1.5", "1e3", "1_0", "x", "1\n", "\u0661", "9" * 13, "9" * 5000])
def test_a_value_that_is_no_whole_number_is_refused(name, value):
    """Only plain digits count, and the message names the parameter."""
    good = {"start_ms": "0", "end_ms": "1000", "audio_stream": "0"}
    with pytest.raises(ClientError, match=name):
        path_window.from_query(_query(**{**good, name: value}))


@pytest.mark.parametrize(("given", "missing"), [("start_ms", "end_ms"), ("end_ms", "start_ms")])
def test_half_a_window_is_refused(given, missing):
    """One time without the other is a mistake, not a request for the whole film."""
    with pytest.raises(ClientError, match=missing):
        path_window.from_query(_query(**{given: "1000"}))


@pytest.mark.parametrize("path", [{}, {"local_path": ""}, {"local_path": " "}])
def test_a_window_without_a_path_is_refused(path):
    """An upload is already cut, so a window needs local_path."""
    with pytest.raises(ClientError, match="local_path"):
        path_window.from_query({**path, "start_ms": "0", "end_ms": "1000"})


@pytest.mark.parametrize(("start", "end"), [("1000", "1000"), ("2000", "1000")])
def test_a_window_must_end_after_it_starts(start, end):
    """An empty or reversed window is refused."""
    with pytest.raises(ClientError, match="before end_ms"):
        path_window.from_query(_query(start_ms=start, end_ms=end))


def test_fifteen_minutes_is_the_longest_window():
    """Exactly 15 minutes passes, one millisecond more doesn't."""
    assert path_window.from_query(_query(start_ms="5000", end_ms=str(5000 + QUARTER_HOUR))) == PathWindow(5000, 5000 + QUARTER_HOUR)
    with pytest.raises(ClientError, match="15 minutes"):
        path_window.from_query(_query(start_ms="5000", end_ms=str(5001 + QUARTER_HOUR)))


@pytest.mark.parametrize(("film_end", "end"), [(9000, 8000), (8000, 8000), (7000, 7000), (1001, 1001)])
def test_an_end_past_the_film_is_cut_to_it(film_end, end):
    """The end moves back to the film's end. The start and the track stay."""
    assert PathWindow(1000, 8000, 1).cut_to(film_end) == PathWindow(1000, end, 1)


@pytest.mark.parametrize("film_end", [1000, 999, 0])
def test_a_start_past_the_film_is_refused(film_end):
    """A window that would hold none of the film is refused."""
    with pytest.raises(ClientError, match="past the end"):
        PathWindow(1000, 8000).cut_to(film_end)
