"""center_channel: surround tracks decode from their centre channel; stereo and mono are never touched."""

import array
import math
import shutil
import subprocess
from unittest import mock

import pytest

from modules.core import center_channel, utils_helpers

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg and ffprobe")


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.delenv("CENTER_CHANNEL", raising=False)


def _tone(tmp_path, layout):
    """One second of a 440 Hz tone in ``layout``, as a WAV file."""
    out = tmp_path / f"{layout.replace('(', '_').replace(')', '')}.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-af",
            f"aformat=channel_layouts={layout}",
            "-y",
            str(out),
        ],
        check=True,
    )
    return str(out)


@pytest.mark.parametrize(
    ("layout", "centre"),
    [
        ("5.1", True),
        ("5.1(side)", True),
        ("7.1", True),
        ("3.0", True),
        ("stereo", False),
        ("mono", False),
        ("quad", False),
        ("2.1", False),
        ("not-a-layout", False),
    ],
)
def test_only_a_layout_with_a_centre_and_more_counts(layout, centre):
    """FC plus at least two other channels; mono is FC alone and stays as it is."""
    assert center_channel.has_centre(layout) is centre


@pytest.mark.parametrize(
    ("layout", "expected"), [("5.1", center_channel.PAN_FILTER), ("7.1", center_channel.PAN_FILTER), ("stereo", None), ("mono", None)]
)
def test_the_filter_follows_the_files_own_layout(tmp_path, layout, expected):
    """Probed from the file: a centre for surround, nothing for stereo or mono."""
    assert center_channel.filter_for(_tone(tmp_path, layout)) == expected


def test_raw_pcm_uploads_are_never_probed():
    """Bazarr's encode=false PCM is mono already: no probe, no filter."""
    with mock.patch.object(center_channel.process_exec, "run_capture") as run:
        assert center_channel.filter_for("/x.raw", input_flags=["-f", "s16le", "-ar", "16000", "-ac", "1"]) is None
    run.assert_not_called()


def test_it_can_be_turned_off(tmp_path, monkeypatch):
    """CENTER_CHANNEL=false keeps the downmix for every layout."""
    monkeypatch.setenv("CENTER_CHANNEL", "false")
    assert center_channel.filter_for(_tone(tmp_path, "5.1")) is None


def test_a_failed_probe_keeps_the_downmix():
    """A file ffprobe can't read is decoded as before."""
    assert center_channel.filter_for("/does/not/exist.mkv") is None


def _rms(path):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-"], capture_output=True, check=True).stdout
    samples = array.array("h", raw)
    return math.sqrt(sum(s * s for s in samples) / max(len(samples), 1))


@pytest.mark.parametrize("layout", ["stereo", "mono"])
def test_stereo_and_mono_are_untouched_end_to_end(tmp_path, layout):
    """The standardization command has no pan for stereo or mono, and its output still carries the tone."""
    source = _tone(tmp_path, layout)
    out = str(tmp_path / "out.wav")
    flags = ["-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1"]
    cmd = utils_helpers._build_ffmpeg_standardization_cmd(source, out, flags, "anull")
    assert "pan=" not in cmd[cmd.index("-af") + 1]
    subprocess.run([part for part in cmd if part not in ("-progress", "pipe:1")], check=True)
    assert _rms(out) > 1000


def test_surround_takes_the_centre_for_both_the_decoder_and_isolation(tmp_path):
    """16 kHz mono gets the mono pan; vocal isolation's 44.1 kHz stereo gets FC on both sides."""
    source = _tone(tmp_path, "5.1")
    mono = utils_helpers._build_ffmpeg_standardization_cmd(source, "o.wav", ["-ar", "16000", "-ac", "1"], "anull")
    stereo = utils_helpers._build_ffmpeg_standardization_cmd(source, "o.wav", ["-ar", "44100", "-ac", "2"], "anull")
    assert mono[mono.index("-af") + 1] == f"{center_channel.PAN_FILTER},anull"
    assert stereo[stereo.index("-af") + 1] == f"{center_channel.PAN_FILTER_STEREO},anull"


def test_the_probe_follows_the_mapped_stream(tmp_path):
    """A video_file or local path with a stereo track first and a 5.1 track second: the stream ffmpeg maps decides."""
    stereo, surround = _tone(tmp_path, "stereo"), _tone(tmp_path, "5.1")
    both = str(tmp_path / "both.mka")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", stereo, "-i", surround, "-map", "0:a", "-map", "1:a", "-c:a", "pcm_s16le", "-y", both],
        check=True,
    )
    assert center_channel.filter_for(both, stream_index=0) is None
    assert center_channel.filter_for(both, stream_index=1) == center_channel.PAN_FILTER
