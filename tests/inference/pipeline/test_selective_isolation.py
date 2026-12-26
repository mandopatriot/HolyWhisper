"""selective_isolation: UVR only on the music stretches, spliced back into the mix; off by default."""

import errno
import importlib
import os
import shutil
import subprocess
import wave
import weakref
from unittest import mock

import numpy as np
import pytest

from modules.core import utils
from modules.inference.engines import worker_channel
from modules.inference.pipeline import selective_isolation as si
from modules.inference.pipeline import sound_tagger, sung_lines
from modules.inference.pipeline.preprocessing import stems
from modules.inference.runtime import resumable_decode

RATE = 16000


@pytest.fixture(autouse=True)
def _clean_context(monkeypatch):
    monkeypatch.setattr(si.scheduler, "update_task_metadata", mock.Mock())
    monkeypatch.setattr(utils.THREAD_CONTEXT, "selective_isolation", None, raising=False)
    monkeypatch.setattr(utils.THREAD_CONTEXT, "isolation_disk_full", False, raising=False)
    monkeypatch.setattr(si.config_sung, "SUNG_LINES_TAGGER_STEP_SEC", 1.0)
    si._TAGS.set(None)


def _sec(start, end):
    """The samples from ``start`` to ``end`` seconds, as a slice."""
    return slice(start * RATE, end * RATE)


def _steps(music_seconds, total):
    """(total, 3) tags with Music 0.9 on ``music_seconds`` and 0 elsewhere."""
    steps = np.zeros((total, 3), dtype=np.float32)
    for second in music_seconds:
        steps[second, 2] = 0.9
    return steps


@pytest.mark.parametrize(
    ("value", "expected"), [(None, None), ("0.5", 0.5), ("abc", None), ("2", 1.0), ("-1", 0.0), ("nan", None), (10**400, None)]
)
def test_a_request_value_becomes_a_threshold(value, expected):
    """Unreadable values are ignored rather than turning the feature on."""
    assert si.from_request(value) == expected


def test_off_by_default_and_a_request_can_turn_it_on(monkeypatch):
    """SELECTIVE_ISOLATION_MUSIC defaults to 0 (off), read fresh from an empty environment; a request's value takes over."""
    saved = os.environ.pop("SELECTIVE_ISOLATION_MUSIC", None)
    try:
        fresh = importlib.reload(si.config_uvr)
        assert fresh.SELECTIVE_ISOLATION_MUSIC == 0.0
        assert si.threshold() == 0.0
        monkeypatch.setattr(utils.THREAD_CONTEXT, "selective_isolation", 0.3, raising=False)
        assert si.threshold() == 0.3
    finally:
        # The environment first, then the reload, so config_uvr ends up matching what the run started with.
        if saved is not None:
            os.environ["SELECTIVE_ISOLATION_MUSIC"] = saved
        importlib.reload(si.config_uvr)


def test_music_seconds_are_padded_and_joined():
    """Seconds 10-11 and 18 join across a 5 s gap once padded; second 40 stands alone; the end is clamped."""
    music = np.zeros(50)
    music[[10, 11, 18, 40]] = 0.8
    assert si.stretches(music, 0.5, 1.0, 42.0) == [(8.0, 21.0), (38.0, 42.0)]
    assert si.stretches(music, 0.9, 1.0, 42.0) == []


def test_the_stem_is_laid_back_at_its_stretches():
    """Outside the stretches the mix is untouched; inside, past the crossfades, it is the stem."""
    mix = np.full(10 * RATE, 0.5, dtype=np.float32)
    spans = [(1.0, 3.0), (6.0, 7.0)]
    stem = np.concatenate([np.full(2 * RATE, -0.25), np.full(RATE, 0.25)]).astype(np.float32)
    out = si.splice(mix, stem, spans)
    fade = int(si.FADE_SEC * RATE)
    assert np.allclose(out[_sec(0, 1)], 0.5) and np.allclose(out[_sec(3, 6)], 0.5) and np.allclose(out[_sec(7, 10)], 0.5)
    assert np.allclose(out[slice(RATE + fade, 3 * RATE - fade)], -0.25)
    assert np.allclose(out[slice(6 * RATE + fade, 7 * RATE - fade)], 0.25)
    assert -0.25 < out[RATE + fade // 2] < 0.5, "the edge is a crossfade, not a jump"


def test_off_isolates_the_whole_file_as_before(monkeypatch):
    """Off, the whole file is isolated through the existing path, unchanged."""
    monkeypatch.setattr(si.config_uvr, "SELECTIVE_ISOLATION_MUSIC", 0.0)
    with mock.patch.object(si.full_band_isolation, "isolate_from_best_input", return_value="/iso.wav") as whole:
        assert si.isolate("/a.wav", "GPU.0", "run") == "/iso.wav"
    whole.assert_called_once_with("/a.wav", "GPU.0", "run")


@pytest.fixture(name="on")
def fixture_on(monkeypatch):
    """Selective isolation at 0.5, with stand-in tagger weights."""
    monkeypatch.setattr(si.config_uvr, "SELECTIVE_ISOLATION_MUSIC", 0.5)
    monkeypatch.setattr(si.sung_models, "tagger_weights", lambda: {})


def test_no_music_skips_uvr(on, monkeypatch):
    """A file with no music never reaches UVR."""
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(30 * RATE, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([], 30))
    run = mock.Mock()
    assert si.isolate("/a.wav", "GPU.0", run) == "/a.wav"
    run.assert_not_called()


def test_music_nearly_everywhere_isolates_the_whole_file(on, monkeypatch):
    """Above WHOLE_FILE_SHARE of music, splicing would save little: the whole file is isolated."""
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(30 * RATE, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps(range(2, 28), 30))
    with mock.patch.object(si.full_band_isolation, "isolate_from_best_input", return_value="/iso.wav") as whole:
        assert si.isolate("/a.wav", "GPU.0", "run") == "/iso.wav"
    whole.assert_called_once()


@pytest.mark.parametrize("music", [range(2, 28), [10]], ids=["music nearly everywhere", "the stretches failed"])
def test_the_whole_files_isolation_has_the_samples_memory(on, monkeypatch, music):
    """They're about 460 MB for two hours, and nobody needs them while the whole file is isolated."""
    samples = []

    def _decode(_path):
        mix = np.zeros(30 * RATE, dtype=np.float32)
        samples.append(weakref.ref(mix))
        return mix

    def _no_ffmpeg(*_args):  # a mock would keep the samples it was called with
        raise OSError("no ffmpeg")

    monkeypatch.setattr(si.vad, "decode_audio", _decode)
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps(music, 30))
    monkeypatch.setattr(si, "_isolate_stretches", _no_ffmpeg)
    monkeypatch.setattr(si.full_band_isolation, "isolate_from_best_input", lambda *_: "gone" if samples[0]() is None else "kept")
    assert si.isolate("/a.wav", "GPU.0", "run") == "gone"


@pytest.mark.parametrize("error", [OSError("no audio"), MemoryError()], ids=["no audio", "full memory"])
def test_a_tagging_failure_isolates_the_whole_file(on, monkeypatch, error):
    """A failure before the decision falls back to today's full isolation."""
    monkeypatch.setattr(si.vad, "decode_audio", mock.Mock(side_effect=error))
    with mock.patch.object(si.full_band_isolation, "isolate_from_best_input", return_value="/iso.wav") as whole:
        assert si.isolate("/a.wav", "GPU.0", "run") == "/iso.wav"
    whole.assert_called_once()


def test_sung_lines_reuse_the_tags(on, monkeypatch):
    """_tag publishes the tags it computes, and the sung-lines pass reads them instead of tagging the same audio again."""
    steps = _steps([3], 700)
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(700 * RATE - RATE // 2, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: steps)
    si._tag("/mix.wav", None)
    with mock.patch.object(sung_lines.sound_tagger, "tags") as tagged:
        reused = sung_lines._steps("/mix.wav", False, None)
    tagged.assert_not_called()
    assert reused.shape == (700, 2) and np.array_equal(reused, steps[:, :2])
    assert si.cached_steps("/other.wav", 1.0) is None and si.cached_steps("/mix.wav", 0.5) is None
    assert si.cached_seconds("/mix.wav") == pytest.approx(699.5)


def test_the_short_audio_guard_uses_the_real_length(on, monkeypatch):
    """699.5 s of audio gives 700 one-second tags; with a 700 s minimum, auto still leaves it alone."""
    monkeypatch.setattr(sung_lines.config_sung, "SUNG_LINES_MIN_AUDIO_SEC", 700)
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(700 * RATE - RATE // 2, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([], 700))
    si._tag("/mix.wav", None)
    assert sung_lines._steps("/mix.wav", True, None) is None


def test_a_tagging_failure_is_recorded(on, monkeypatch):
    """/history says the request fell back, and why."""
    recorder = mock.Mock()
    monkeypatch.setattr(si.scheduler, "update_task_metadata", recorder)
    monkeypatch.setattr(si.vad, "decode_audio", mock.Mock(side_effect=OSError("no audio")))
    with mock.patch.object(si.full_band_isolation, "isolate_from_best_input", return_value="/iso.wav"):
        si.isolate("/a.wav", "GPU.0", "run")
    record = recorder.call_args.kwargs["selective_isolation"]
    assert record["outcome"] == "fallback: tagging OSError" and record["threshold"] == 0.5 and "tag_sec" in record


def test_a_failed_cut_leaves_no_file_and_keeps_its_time(on, monkeypatch, tmp_path):
    """ffmpeg failing on the cut: the joined file is removed, the cut's seconds are recorded, and the whole file is isolated."""
    monkeypatch.setattr(si.config, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(si.full_band_isolation, "isolation_input", lambda path: path)
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(40 * RATE, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([10], 40))

    def failing_cut(source, spans, out):
        open(out, "wb").close()
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(si, "_cut", failing_cut)
    recorder = mock.Mock()
    monkeypatch.setattr(si.scheduler, "update_task_metadata", recorder)
    run = mock.Mock()
    with mock.patch.object(si.full_band_isolation, "isolate_from_best_input", return_value="/iso.wav"):
        assert si.isolate("/a.wav", "GPU.0", run) == "/iso.wav"
    run.assert_not_called()
    assert not list(tmp_path.iterdir()), "the joined file is removed"
    records = [c.kwargs["selective_isolation"] for c in recorder.call_args_list if "selective_isolation" in c.kwargs]
    assert "cut_sec" in records[-1] and records[-1]["outcome"] == "fallback: RuntimeError"


def _isolate_music(monkeypatch, tmp_path, run):
    """One request with music at second 10 of 40: the path to decode, the outcome in its record, and the isolations of the whole file."""
    monkeypatch.setattr(si.config, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(si.full_band_isolation, "isolation_input", lambda path: path)
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(40 * RATE, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([10], 40))
    monkeypatch.setattr(si, "_cut", lambda source, spans, out: open(out, "wb").close())
    recorder = mock.Mock()
    monkeypatch.setattr(si.scheduler, "update_task_metadata", recorder)
    with mock.patch.object(si.full_band_isolation, "isolate_from_best_input", return_value="/iso.wav") as whole:
        path = si.isolate("/a.wav", "GPU.0", run)
    outcomes = [c.kwargs["selective_isolation"].get("outcome") for c in recorder.call_args_list if "selective_isolation" in c.kwargs]
    return path, outcomes[-1], whole.call_count


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OSError(errno.ENOSPC, "No space left on device", "/data/tmp/job_1"), ("/a.wav", "skipped: the disk is full", 0)),
        (RuntimeError("no"), ("/iso.wav", "fallback: RuntimeError", 1)),
    ],
    ids=["full disk", "another failure"],
)
def test_a_disk_too_full_for_the_stretches_is_not_tried_with_the_whole_file(on, monkeypatch, tmp_path, error, expected):
    """UVR gives its input back after any failure. The whole file needs more room than the stretches, so a full disk ends it there."""
    # An isolation earlier in this request ended the other way, which must not count here.
    monkeypatch.setattr(utils.THREAD_CONTEXT, "isolation_disk_full", isinstance(error, RuntimeError), raising=False)

    def preprocess_audio(path, **_kwargs):
        if not stems.skip_if_disk_is_full(error):
            stems.give_up(path, error, "[UVR] Processing failed on GPU.0")
        return path

    def run(path, _unit_id, force):
        manager = mock.Mock(preprocess_audio=preprocess_audio)
        return resumable_decode.separate(manager, path, force=force, stage="Vocal Separation", preemption_check=mock.Mock())

    assert _isolate_music(monkeypatch, tmp_path, run) == expected
    assert not list(tmp_path.iterdir()), "the joined file is removed"


@pytest.mark.parametrize(("whole_file_works", "mark"), [(True, None), (False, "skipped")])
def test_the_whole_files_isolation_decides_the_mark_in_the_history(on, monkeypatch, tmp_path, whole_file_works, mark):
    """The stretches' skip is no skip of the job when the whole file is isolated after it."""
    tried, task = [], {}

    def preprocess_audio(path, **_kwargs):
        tried.append(path)
        if len(tried) == 2 and whole_file_works:
            return "/iso.wav"
        task["isolation_cpu_reason"] = task.get("isolation_cpu_reason", "NVIDIA ran out of memory")  # the stretches' card
        stems.give_up(path, RuntimeError("no"), "[UVR] Processing failed on GPU.0")
        return path

    def run(path, _unit_id, force):
        manager = mock.Mock(preprocess_audio=preprocess_audio)
        return resumable_decode.separate(manager, path, force=force, stage="Vocal Separation", preemption_check=mock.Mock())

    monkeypatch.setattr(si.scheduler, "update_task_metadata", task.update)
    monkeypatch.setattr(si.config, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(40 * RATE, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([10], 40))
    monkeypatch.setattr(si, "_cut", lambda source, spans, out: open(out, "wb").close())
    assert si.isolate("/a.wav", "GPU.0", run) == ("/iso.wav" if whole_file_works else "/a.wav")
    assert len(tried) == 2 and task["isolation"] == mark
    assert (task["isolation_skip_reason"] is None, task["isolation_cpu_reason"]) == (whole_file_works, None)


def test_a_full_disk_earlier_in_the_request_does_not_count(on, monkeypatch, tmp_path):
    """Language detection's own isolation met a full disk, and here the isolation itself fails: the whole file is isolated."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "isolation_disk_full", True, raising=False)
    run = mock.Mock(side_effect=RuntimeError("the worker died"))
    assert _isolate_music(monkeypatch, tmp_path, run) == ("/iso.wav", "fallback: RuntimeError", 1)


def test_a_separation_that_hangs_is_not_tried_with_the_whole_film(on, monkeypatch, tmp_path):
    """The card hangs for that one too, for another half an hour."""
    run = mock.Mock(side_effect=worker_channel.WorkerTimeoutError("got no further"))
    with pytest.raises(worker_channel.WorkerTimeoutError):
        _isolate_music(monkeypatch, tmp_path, run)
    assert run.call_count == 1


@pytest.mark.parametrize("step", ["tagging", "splice"])
def test_a_full_memory_isolates_the_whole_file(on, monkeypatch, tmp_path, step):
    """The samples the failed step held are free again before the whole file's isolation starts."""
    held, stem = [], tmp_path / "stem.wav"
    stem.write_bytes(b"x")

    def out_of_memory(*_args, **_kwargs):
        samples = np.zeros(10, dtype=np.float32)
        held.append(weakref.ref(samples))
        raise MemoryError

    monkeypatch.setattr(si, {"tagging": "_tag", "splice": "splice"}[step], out_of_memory)
    monkeypatch.setattr(si, "_whole", lambda *_args: "/iso.wav" if held[0]() is None else "still held")
    path, outcome, _ = _isolate_music(monkeypatch, tmp_path, mock.Mock(return_value=str(stem)))
    assert (path, outcome) == ("/iso.wav", "fallback: tagging MemoryError" if step == "tagging" else "fallback: MemoryError")


def test_a_disk_that_fills_up_at_the_splice_ends_it_too(on, monkeypatch, tmp_path):
    """The stem fitted, the spliced audio doesn't."""
    stem = tmp_path / "stem.wav"
    stem.write_bytes(b"x")
    monkeypatch.setattr(si, "_write_wav", mock.Mock(side_effect=OSError(errno.ENOSPC, "No space left on device")))
    assert _isolate_music(monkeypatch, tmp_path, mock.Mock(return_value=str(stem))) == ("/a.wav", "skipped: the disk is full", 0)
    assert not list(tmp_path.iterdir()), "the joined file and the stem are removed"


@pytest.mark.parametrize("step", ["_cut", "_write_wav", "separation"], ids=["at the cut", "at the splice", "in the separation"])
def test_a_disk_that_fills_up_is_a_skipped_isolation_in_the_history(on, monkeypatch, tmp_path, step):
    """The job has the mark and the reason, wherever it happened. The separation's own reason names the folder, and stays."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "isolation_disk_full", True, raising=False)  # left by the thread's last job
    task = {}
    stem = tmp_path / "stem.wav"
    stem.write_bytes(b"x")

    def preprocess_audio(path, **_kwargs):
        full = step == "separation" and stems.skip_if_disk_is_full(OSError(errno.ENOSPC, "No space left on device", "/data/tmp"))
        return path if full else str(stem)

    def run(path, _unit_id, force):
        manager = mock.Mock(preprocess_audio=preprocess_audio)
        return resumable_decode.separate(manager, path, force=force, stage="Vocal Separation", preemption_check=mock.Mock())

    monkeypatch.setattr(si.scheduler, "update_task_metadata", task.update)
    monkeypatch.setattr(si.config, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(40 * RATE, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([10], 40))
    monkeypatch.setattr(si, "_cut", lambda source, spans, out: open(out, "wb").close())
    if step != "separation":
        monkeypatch.setattr(si, step, mock.Mock(side_effect=OSError(errno.ENOSPC, "No space left on device")))
    assert si.isolate("/a.wav", "GPU.0", run) == "/a.wav"
    assert (task["isolation"], task["selective_isolation"]["outcome"]) == ("skipped", "skipped: the disk is full")
    folder = ": '/data/tmp'" if step == "separation" else ""
    assert task["isolation_skip_reason"] == f"the disk is full: [Errno 28] No space left on device{folder}"


def test_a_full_ram_folder_sends_the_pieces_to_the_disk(on, monkeypatch, tmp_path):
    """The stretches were left as they are, though the disk had room."""
    ram, disk = tmp_path / "ram", tmp_path / "disk"
    ram.mkdir()
    disk.mkdir()
    stem = tmp_path / "stem.wav"
    stem.write_bytes(b"x")
    asked = []

    def folder(required_bytes=0):
        asked.append(required_bytes)
        return str(disk)

    monkeypatch.setattr(si.config, "get_temp_dir", folder)
    path, outcome, whole = _isolate_music(monkeypatch, ram, mock.Mock(return_value=str(stem)))
    assert (os.path.dirname(path), outcome, whole) == (str(disk), "stretches", 0)
    assert asked == [5 * 2 * RATE, 40 * 2 * RATE]  # second 10 with 2 s on each side, then the whole mix, at 16 kHz


@pytest.mark.parametrize(("source", "expected"), [(None, 64_000), ({"path": "/tv/film.mkv"}, 352_800)])
def test_the_room_the_cut_needs(source, expected):
    """Two seconds of the 16 kHz WAV, or of the film's own sound at 44.1 kHz in stereo."""
    token = si.full_band_isolation._SOURCE.set(source)
    try:
        assert si.full_band_isolation.input_bytes(2.0) == expected
    finally:
        si.full_band_isolation._SOURCE.reset(token)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and os.path.exists("/dev/full")), reason="needs ffmpeg and /dev/full")
def test_a_disk_that_fills_up_while_ffmpeg_cuts_is_a_full_disk(tmp_path):
    """ffmpeg gives no error number, so the whole file was isolated, which needs more room still."""
    source, full = tmp_path / "in.wav", tmp_path / "out.wav"
    si._write_wav(str(source), np.zeros(30 * RATE, dtype=np.float32))
    full.symlink_to("/dev/full")
    with pytest.raises(RuntimeError) as failed:
        si._cut(str(source), [(0.0, 20.0)], str(full))
    assert stems.full_disk_code(failed.value) == errno.ENOSPC


def test_the_tagger_reads_music_from_the_same_pass(monkeypatch):
    """music=True adds AudioSet's Music as a third column; without it the tags are unchanged."""
    probabilities = np.zeros((4, 527), dtype=np.float32)
    probabilities[:, sound_tagger._MUSIC] = 0.7
    probabilities[:, sound_tagger._SPEECH] = 0.2
    monkeypatch.setattr(sound_tagger, "_forward", lambda weights, clips: probabilities[: len(clips)])
    out = sound_tagger.tags(np.zeros(2 * RATE, dtype=np.float32), {}, music=True)
    assert out.shape[1] == 3 and np.allclose(out[:, 0], 0.2) and np.allclose(out[:, 2], 0.7)
    assert sound_tagger.tags(np.zeros(2 * RATE, dtype=np.float32), {}).shape[1] == 2


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _read(path):
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"], capture_output=True, check=True
    ).stdout
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _write(path, audio):
    with wave.Wave_write(str(path)) as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


@needs_ffmpeg
def test_end_to_end_only_the_music_stretches_are_isolated(on, monkeypatch, tmp_path):
    """Real ffmpeg cut: one UVR call gets exactly the stretches' audio, and its stem lands back where it came from."""
    monkeypatch.setattr(si.config, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(si.full_band_isolation, "isolation_input", lambda path: path)
    monkeypatch.setattr(si.vad, "decode_audio", _read)
    mix = np.full(40 * RATE, 0.4, dtype=np.float32)
    source = tmp_path / "mix.wav"
    _write(source, mix)
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([10, 11, 30], 40))
    calls = []

    def fake_uvr(path, unit_id, force):
        cut = _read(path)
        calls.append(len(cut))
        stem = tmp_path / "stem.wav"
        _write(stem, np.full(len(cut), -0.2, dtype=np.float32))
        return str(stem)

    out = si.isolate(str(source), "GPU.0", fake_uvr)
    spliced = _read(out)
    spans = si.stretches(_steps([10, 11, 30], 40)[:, 2], 0.5, 1.0, 40.0)
    assert spans == [(8.0, 14.0), (28.0, 33.0)]
    assert calls == [11 * RATE], "one UVR call, the two stretches end to end, to the sample"
    assert len(spliced) == len(mix)
    assert np.allclose(spliced[_sec(0, 8)], 0.4, atol=1e-3) and np.allclose(spliced[_sec(14, 28)], 0.4, atol=1e-3)
    assert np.allclose(spliced[_sec(9, 13)], -0.2, atol=1e-3) and np.allclose(spliced[_sec(29, 32)], -0.2, atol=1e-3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mix.wav", out.rsplit("/", 1)[-1]], "the cut and the stem are removed"


@needs_ffmpeg
def test_the_task_record_carries_the_share_and_the_phase_times(on, monkeypatch, tmp_path):
    """/history gets selective_isolation: threshold, stretches, share, and tagging, cut, UVR and splice times."""
    monkeypatch.setattr(si.config, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(si.full_band_isolation, "isolation_input", lambda path: path)
    monkeypatch.setattr(si.vad, "decode_audio", _read)
    source = tmp_path / "mix.wav"
    _write(source, np.full(40 * RATE, 0.4, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([10], 40))

    def fake_uvr(path, unit_id, force):
        stem = tmp_path / "stem.wav"
        _write(stem, np.zeros(len(_read(path)), dtype=np.float32))
        return str(stem)

    recorder = mock.Mock()
    monkeypatch.setattr(si.scheduler, "update_task_metadata", recorder)
    si.isolate(str(source), "GPU.0", fake_uvr)
    record = recorder.call_args.kwargs["selective_isolation"]
    assert record["threshold"] == 0.5 and record["stretches"] == 1 and record["isolated_sec"] == 5.0
    assert record["total_sec"] == 40.0 and record["share"] == 0.125 and record["outcome"] == "stretches"
    assert {"tag_sec", "cut_sec", "uvr_sec", "splice_sec"} <= set(record)


def test_no_music_is_recorded_too(on, monkeypatch):
    """A request that skipped UVR says so in its record."""
    monkeypatch.setattr(si.vad, "decode_audio", lambda path: np.zeros(30 * RATE, dtype=np.float32))
    monkeypatch.setattr(si.sound_tagger, "tags", lambda *a, **k: _steps([], 30))
    recorder = mock.Mock()
    monkeypatch.setattr(si.scheduler, "update_task_metadata", recorder)
    si.isolate("/a.wav", "GPU.0", mock.Mock())
    record = recorder.call_args.kwargs["selective_isolation"]
    assert record["outcome"] == "no music" and record["stretches"] == 0 and record["share"] == 0.0


def test_a_failed_splice_leaves_no_output_file(monkeypatch, tmp_path):
    """Decoding the stem fails: the half-made spliced file is removed before the error goes on to the fallback."""
    monkeypatch.setattr(si.config, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(si.vad, "decode_audio", mock.Mock(side_effect=OSError("bad stem")))
    monkeypatch.setattr(si, "_write_wav", lambda path, audio: open(path, "wb").close())
    with pytest.raises(OSError):
        si._splice_to_file(np.zeros(RATE, dtype=np.float32), "/stem.wav", [(0.0, 0.5)])
    assert not list(tmp_path.iterdir())
