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
        ["ffmpeg", "-nostdin", "-v", "error", "-i", stereo, "-i", surround, "-map", "0:a", "-map", "1:a", "-c:a", "flac", "-y", both],
        check=True,
    )
    assert center_channel.filter_for(both, stream_index=0) is None
    assert center_channel.filter_for(both, stream_index=1) == center_channel.PAN_FILTER


def _two_tracks(tmp_path, *, default_stereo):
    """A stereo track (index 0) and a 5.1 track (index 1); the stereo one marked default or neither."""
    stereo, surround = _tone(tmp_path, "stereo"), _tone(tmp_path, "5.1")
    out = str(tmp_path / f"two-{default_stereo}.mka")
    dispositions = ["-disposition:a:0", "default" if default_stereo else "0", "-disposition:a:1", "0"]
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            stereo,
            "-i",
            surround,
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "flac",
            *dispositions,
            "-y",
            out,
        ],
        check=True,
    )
    return out


def _ffmpeg_pick(path):
    """The stream index ffmpeg decodes by itself, from its "Stream mapping" lines."""
    log = subprocess.run(["ffmpeg", "-nostdin", "-i", path, "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    return int(log.split("Stream mapping:")[1].split("Stream #0:")[1].split()[0])


@pytest.mark.parametrize("default_stereo", [True, False])
def test_with_no_mapping_the_probed_stream_is_the_one_ffmpeg_decodes(tmp_path, default_stereo):
    """ffmpeg picks a default stream, else the widest; the plan probes and maps that same stream."""
    path = _two_tracks(tmp_path, default_stereo=default_stereo)
    picked = _ffmpeg_pick(path)
    pan, mapped = center_channel.plan(path)
    if default_stereo:
        assert picked == 0 and (pan, mapped) == (None, None)
    else:
        assert picked == 1 and (pan, mapped) == (center_channel.PAN_FILTER, 1)


def test_the_plan_is_mapped_in_the_command(tmp_path):
    """With no mapping of its own, a surround source gets "-map 0:<the probed stream>" with the pan."""
    path = _two_tracks(tmp_path, default_stereo=False)
    cmd = utils_helpers._build_ffmpeg_standardization_cmd(path, "o.wav", ["-ar", "16000", "-ac", "1"], "anull")
    assert cmd[cmd.index("-map") + 1] == "0:1"
    assert cmd[cmd.index("-af") + 1] == f"{center_channel.PAN_FILTER},anull"


def test_a_delay_keeps_the_centre_channel(tmp_path):
    """A start-delay correction goes in front of the pan, not in place of it."""
    source = _tone(tmp_path, "5.1")
    cmd = utils_helpers._build_ffmpeg_standardization_cmd(
        source, "o.wav", ["-ar", "16000", "-ac", "1"], "anull", delay_filter="adelay=120:all=1"
    )
    assert cmd[cmd.index("-af") + 1] == f"adelay=120:all=1,{center_channel.PAN_FILTER},anull"


def test_without_a_centre_nothing_is_mapped(tmp_path):
    """Stereo with no mapping: no pan and no -map, exactly as before."""
    cmd = utils_helpers._build_ffmpeg_standardization_cmd(_tone(tmp_path, "stereo"), "o.wav", ["-ar", "16000", "-ac", "1"], "anull")
    assert "-map" not in cmd


def test_a_failed_layout_read_is_tried_again(monkeypatch):
    """ffmpeg -layouts failing once doesn't switch the centre channel off until a restart."""
    monkeypatch.setattr(center_channel, "_LAYOUTS", {})
    real = center_channel._run
    calls = []

    def flaky(command):
        calls.append(command[0])
        return [] if len(calls) == 1 else real(command)

    monkeypatch.setattr(center_channel, "_run", flaky)
    assert center_channel.has_centre("5.1") is False
    assert center_channel.has_centre("5.1") is True
    assert center_channel.has_centre("7.1") is True
    assert calls == ["ffmpeg", "ffmpeg"]


@pytest.mark.parametrize(("channel", "kept"), [("FC", True), ("FL", False), ("FR", False), ("LFE", False), ("BL", False), ("BR", False)])
def test_the_pan_keeps_only_the_centre(tmp_path, channel, kept):
    """A 5.1 tone in one channel: through the pan it survives only when that channel is FC."""
    source = str(tmp_path / f"only-{channel}.wav")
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
            f"pan=5.1|{channel}=c0",
            "-y",
            source,
        ],
        check=True,
    )
    out = str(tmp_path / f"pan-{channel}.wav")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", source, "-af", center_channel.PAN_FILTER, "-ar", "16000", "-ac", "1", "-y", out],
        check=True,
    )
    assert (_rms(out) > 1000) is kept


def _surround(tmp_path, front, centre):
    """A minute of 5.1 with ``front`` in FL and FR and ``centre`` in FC, both ffmpeg expressions."""
    out = tmp_path / "surround.wav"
    source = f"aevalsrc='{front}|{front}|{centre}|0|0|0':c=5.1:s=8000:d=60"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", source, "-y", str(out)], check=True)
    return str(out)


_MUSIC = "0.1*sin(880*PI*t)*lt(t,50)"
_VOICE = "0.1*sin(600*PI*t)"


@pytest.mark.parametrize(
    ("front", "centre", "expected"),
    [
        (_MUSIC, "0", None),
        (_MUSIC, f"0.001*{_VOICE}", None),
        (_MUSIC, f"{_VOICE}*lt(t,10)", None),
        (_MUSIC, f"{_VOICE}*lt(t,20)", center_channel.PAN_FILTER),
        (_MUSIC, _VOICE, center_channel.PAN_FILTER),
        (f"0.003*{_MUSIC}", f"{_VOICE}*lt(t,10)", center_channel.PAN_FILTER),
    ],
    ids=["empty", "far under", "mostly empty", "half empty", "full", "a long quiet stretch"],
)
def test_an_empty_centre_keeps_the_downmix(tmp_path, monkeypatch, front, centre, expected):
    """A concert mixed without a centre isn't decoded from it; a film with music or quiet for long still is."""
    source = _surround(tmp_path, front, centre)
    assert center_channel.filter_for(source) == center_channel.PAN_FILTER  # too short to judge
    monkeypatch.setattr(center_channel, "_MIN_CHECK_SEC", 30)
    assert center_channel.filter_for(source) == expected
