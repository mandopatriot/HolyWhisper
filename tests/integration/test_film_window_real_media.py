"""The window cut out of a library file, against what a client would upload for it: real ffmpeg on small films made here.

The client is the whisper-subtitles plugin. Its piece holds a copy of the track's packets that start inside the
window, with times counted from the first of them. Both the piece and the cut go through the server's own
standardization, so what is compared is the sound the engines get. Every film's sound is the same noise, whose
loudness changes all the time, so a stretch of it is found again in only one place.
"""

import json
import os
import shutil
import struct
import subprocess
import wave

import numpy as np
import pytest

from modules.api.support import film_window
from modules.api.support.client_errors import ClientError
from modules.api.support.path_window import PathWindow
from modules.core import config, utils

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")

RATE = 16000
SECONDS = 24
PICTURE = ["-f", "lavfi", "-i", f"testsrc2=size=64x64:rate=24:duration={SECONDS}"]
BOTH = ["-map", "0:v", "-map", "1:a", "-c:v", "mpeg4"]
UNEVEN = f"testsrc2=size=64x64:rate=24:duration={SECONDS},select='not(mod(n,5))+gt(mod(n,48),20)'"

#: Every film: ffmpeg's arguments, and the second at which its sound starts.
FILMS = {
    "plain": ([*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "ac3"], 0),
    "late sound": ([*PICTURE, "-itsoffset", "1.7", "-i", "noise.wav", *BOTH, "-c:a", "ac3"], 1.7),
    "late picture": (["-itsoffset", "9.1", *PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "ac3"], 0),
    "first timestamp not zero": ([*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "ac3", "-output_ts_offset", "5.3"], 5.3),
    "uneven frame rate": (["-f", "lavfi", "-i", UNEVEN, "-i", "noise.wav", *BOTH, "-fps_mode", "vfr", "-c:a", "ac3"], 0),
    "sound only": (["-i", "noise.wav", "-c:a", "ac3"], 0),
    "no index": ([*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "ac3", "-live", "1"], 0),
    "5.1": ([*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "eac3", "-af", "pan=5.1|FC=c0|FL=0.2*c0|FR=0.2*c0"], 0),
    "aac": ([*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "aac"], 0),
    "opus": ([*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "opus", "-strict", "-2"], 0),
    "mp3 at 44.1 kHz": ([*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "libmp3lame", "-ar", "44100"], 0),
    "pcm": ([*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "pcm_s16le"], 0),
}
#: From the start, before a late picture, and one whose decode starts in the middle of the film.
WINDOWS = [PathWindow(0, 8000), PathWindow(6100, 14100), PathWindow(12345, 20345)]


def _run(*arguments):
    return subprocess.run([str(part) for part in arguments], capture_output=True, check=True).stdout


def _ffmpeg(*arguments):
    _run("ffmpeg", "-y", "-loglevel", "error", *arguments)


def _samples(path):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels()) == (RATE, 1)
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(float)


def _standardized(path):
    """The file as the server gives it to an engine."""
    return _samples(utils.convert_to_wav(str(path), input_flags=[]))


def _late_by_ms(sound, reference, at_ms):
    """How much later than ``reference`` ``sound`` holds the second of noise at ``at_ms``. It looks 200 ms to both sides."""
    start, reach = at_ms * RATE // 1000, RATE // 5
    first, end = start - reach, start + RATE + reach
    wanted, around = reference[start:][:RATE], sound[first:end]
    assert np.abs(wanted).max() > 100
    size = 2 * len(around)
    match = np.fft.irfft(np.fft.rfft(around, size) * np.fft.rfft(wanted, size).conj(), size)[: 2 * reach + 1]
    return (int(np.argmax(match)) - reach) * 1000 / RATE


@pytest.fixture(name="folder", scope="module")
def fixture_folder(tmp_path_factory):
    """The library, with the noise all films are made of."""
    folder = tmp_path_factory.mktemp("library")
    rng = np.random.default_rng(1)
    loudness = np.repeat(rng.uniform(0.02, 1, SECONDS * 20), RATE // 20)
    noise = rng.normal(0, 0.12, SECONDS * RATE).clip(-1, 1) * loudness
    (folder / "noise.raw").write_bytes((noise * 32767).astype("<i2").tobytes())
    _ffmpeg("-f", "s16le", "-ar", RATE, "-ac", "1", "-i", folder / "noise.raw", folder / "noise.wav")
    return folder


@pytest.fixture(name="library", autouse=True)
def fixture_library(folder, monkeypatch):
    """The library is the one approved folder."""
    monkeypatch.setattr(config, "APPROVED_ROOTS", [str(folder)])
    return folder


def _film(library, name, arguments):
    path = library / f"{name}.mkv"
    if not path.exists():
        _ffmpeg(*[library / part if str(part).endswith((".wav", ".ac3")) else part for part in arguments], path)
    return str(path)


def _uploaded_piece(film, window):
    """The plugin's piece of the first track: ``(path, the film's millisecond it starts at)``.

    The plugin takes a packet's time as the file stores it. ffmpeg's packet times have the codec's delay taken off.
    """
    entries = "stream=sample_rate,initial_padding:packet=pts"
    facts = json.loads(_run("ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", entries, "-of", "json", film))
    track = facts["streams"][0]
    delay = round(track.get("initial_padding", 0) * 1000 / int(track["sample_rate"]) + 0.01)
    first = min(packet["pts"] for packet in facts["packets"] if packet["pts"] + delay >= window.start_ms)
    piece = os.path.splitext(film)[0] + ".piece.mka"
    outside = f"noise=drop='lt(pts,{first})+gte(pts,{window.end_ms - delay})'"
    _ffmpeg("-copyts", "-i", film, "-map", "0:a:0", "-c", "copy", "-bsf:a", outside, piece)
    return piece, first + delay


@pytest.mark.parametrize("window", WINDOWS, ids=lambda window: f"from {window.start_ms}")
@pytest.mark.parametrize("name", FILMS)
def test_the_cut_holds_what_the_client_would_upload(library, name, window):
    """The same sound within 20 ms at the window's start, middle and end, in a file of exactly the window's length."""
    arguments, sound_from = FILMS[name]
    film = _film(library, name, arguments)
    cut = _standardized(film_window.cut(film, window))
    assert len(cut) == (window.end_ms - window.start_ms) * RATE // 1000
    piece, piece_from = _uploaded_piece(film, window)
    uploaded = np.concatenate([np.zeros((piece_from - window.start_ms) * RATE // 1000), _standardized(piece)])
    first = max(0, int(sound_from * 1000) - window.start_ms) + 300
    late = [_late_by_ms(cut, uploaded, at) for at in (first, 6500)]
    assert max(map(abs, late)) <= 20, late


def _noise(library, window, sound_from=0.0):
    """The noise itself, as it should lie in the window."""
    padded = np.concatenate([np.zeros(int(sound_from * RATE)), _samples(library / "noise.wav")])
    first, end = window.start_ms * RATE // 1000, window.end_ms * RATE // 1000
    return padded[first:end]


@pytest.mark.parametrize("window", WINDOWS, ids=lambda window: f"from {window.start_ms}")
def test_truehd_lies_where_the_film_has_it(library, window):
    """TrueHD can only be decoded from some packets on, and an uploaded piece that starts between two of them plays early.

    So the cut is compared with the film's own sound here.
    """
    arguments = [*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "truehd", "-strict", "-2", "-max_interval", "128", "-ar", "48000"]
    cut = _standardized(film_window.cut(_film(library, "truehd", arguments), window))
    assert max(abs(_late_by_ms(cut, _noise(library, window), at)) for at in (300, 6500)) <= 20


@pytest.mark.parametrize("from_ms", [0, 6100, 12345])
@pytest.mark.parametrize("name, more", [("recording.ts", ["-muxdelay", "0"]), ("disc.m2ts", ["-muxdelay", "0", "-mpegts_m2ts_mode", "1"])])
def test_a_clock_that_starts_hours_in(library, name, more, from_ms):
    """A recording and a Blu-ray keep the clock they were cut from. Windows are asked for on that clock."""
    film = library / name
    if not film.exists():
        _ffmpeg(*PICTURE, "-i", library / "noise.wav", *BOTH[:-1], "mpeg2video", "-c:a", "ac3", *more, "-output_ts_offset", "9000", film)
    window = PathWindow(9_000_000 + from_ms, 9_008_000 + from_ms)
    cut = _standardized(film_window.cut(str(film), window))
    assert len(cut) == 8 * RATE
    late = [_late_by_ms(cut, _noise(library, PathWindow(from_ms, from_ms + 8000)), at) for at in (300, 6500)]
    assert max(map(abs, late)) <= 20, late


def test_the_wanted_track_is_cut(library):
    """audio_stream counts the audio tracks only, from 0."""
    arguments = [*PICTURE, "-f", "lavfi", "-i", f"sine=duration={SECONDS}", "-i", "noise.wav", "-map", "0:v", "-map", "1:a", "-map", "2:a"]
    film = _film(library, "two tracks", [*arguments, "-c:v", "mpeg4", "-c:a", "ac3"])
    window = PathWindow(6100, 14100, 1)
    assert abs(_late_by_ms(_standardized(film_window.cut(film, window)), _noise(library, window), 3000)) <= 20
    with pytest.raises(ClientError, match="no audio track 2") as refused:
        film_window.cut(film, PathWindow(0, 8000, 2))
    assert refused.value.status_code == 422


@pytest.mark.parametrize(
    ("name", "arguments", "window"),
    [
        ("sound from 10 s", [*PICTURE, "-itsoffset", "10", "-i", "noise.wav", *BOTH, "-c:a", "ac3"], PathWindow(1000, 9000)),
        ("sound to 5 s", [*PICTURE, "-i", "noise.wav", *BOTH, "-c:a", "ac3", "-af", "atrim=end=5"], PathWindow(12000, 20000)),
    ],
)
def test_a_window_without_any_sound_is_silence(library, name, arguments, window):
    """Before the track's first sample or after its last one: not an empty file, it has the window's length."""
    with wave.open(film_window.cut(_film(library, name, arguments), window), "rb") as wav:
        assert wav.getnframes() == 8 * wav.getframerate()
        assert not any(wav.readframes(wav.getnframes()))


def test_the_sound_after_a_hole_stays_in_its_place(library):
    """Packets missing from the track leave silence, and what follows doesn't move forward."""
    whole = _film(library, "plain", FILMS["plain"][0])
    film = str(library / "hole.mkv")
    for missing in (60, 3000):
        _ffmpeg("-i", whole, "-c", "copy", "-bsf:a", f"noise=drop='between(pts,15000,{15000 + missing})'", film)
        window = PathWindow(12345, 20345)
        assert abs(_late_by_ms(_standardized(film_window.cut(film, window)), _noise(library, window), 6500)) <= 20


def test_a_track_that_turns_from_stereo_to_surround(library):
    """The sound stays in its place across the change, and a window in the surround part has its six channels."""
    _ffmpeg("-i", library / "noise.wav", "-t", "9.984", "-ac", "2", "-ar", "48000", "-c:a", "ac3", library / "first.ac3")
    pan = ["-ar", "48000", "-af", "pan=5.1|FC=c0|FL=0.2*c0|FR=0.2*c0"]
    _ffmpeg("-ss", "9.984", "-i", library / "noise.wav", *pan, "-c:a", "ac3", library / "second.ac3")
    (library / "both.ac3").write_bytes((library / "first.ac3").read_bytes() + (library / "second.ac3").read_bytes())
    film = _film(library, "turns", [*PICTURE, "-i", "both.ac3", *BOTH, "-c:a", "copy"])
    for window, channels in ((PathWindow(6100, 14100), 2), (PathWindow(12345, 20345), 6)):
        cut = film_window.cut(film, window)
        with wave.open(cut, "rb") as wav:
            assert wav.getnchannels() == channels
        sound = _standardized(cut)
        assert len(sound) == 8 * RATE
        assert max(abs(_late_by_ms(sound, _noise(library, window), at)) for at in (300, 6500)) <= 20


def _with_length(film, milliseconds):
    """A copy of the film whose header says it is this long. It's a Matroska Duration, eight bytes of float."""
    data = bytearray(open(film, "rb").read())
    at = data.index(b"\x44\x89\x88") + 3
    struct.pack_into(">d", data, at, milliseconds)
    path = film.replace(".mkv", f" {milliseconds}.mkv")
    with open(path, "wb") as copy:
        copy.write(data)
    return path


def test_an_end_past_the_film_is_its_length_rounded_up(library):
    """A client that knows the length rounded down would refuse an earlier end. One before the film's end stays."""
    film = _with_length(_film(library, "plain", FILMS["plain"][0]), 24100.2)
    cut = film_window.cut(film, PathWindow(20000, 60000))
    assert cut.answer == {"start_ms": 20000, "end_ms": 24101, "audio_stream": 0, "file_size": os.path.getsize(film)}
    assert len(_standardized(cut)) == 4101 * RATE // 1000
    assert film_window.cut(film, PathWindow(20000, 24100)).answer["end_ms"] == 24100
    with pytest.raises(ClientError, match="past the end"):
        film_window.cut(film, PathWindow(24101, 60000))


def test_a_length_counted_from_the_first_timestamp(library):
    """The film ends at 29.3 s, but its header says 24 s. A window there is cut at the real end."""
    film = _with_length(_film(library, "first timestamp not zero", FILMS["first timestamp not zero"][0]), 24000)
    assert 29290 <= film_window.cut(film, PathWindow(26000, 60000)).answer["end_ms"] <= 29360
    assert film_window.cut(film, PathWindow(20000, 28000)).answer["end_ms"] == 28000
