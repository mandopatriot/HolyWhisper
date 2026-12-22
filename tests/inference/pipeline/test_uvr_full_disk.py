"""A full disk ends vocal isolation at once and the job goes on, unless only the finished vocals' folder was full.

The pieces of a long file always go to the job's own folder. When that was full, every other folder for the
finished vocals ran the whole isolation again and failed at the same place, and an NVIDIA card's CPU retry did too.
"""

import errno
import gc
import os
import tempfile
import types
from unittest import mock

import pytest

from modules.core import config, job_temp, utils
from modules.inference.pipeline import preprocessing, preprocessing_worker
from modules.inference.pipeline.preprocessing import chunk_folder, helpers, stems
from modules.inference.runtime import model_manager

TASK = "aaaaaaaa-1111-4111-8111-111111111111"


class ExportError(RuntimeError):
    """audio-separator's AudioExportError: it has the file's path, and the OSError as its cause."""

    path = None


def _no_room(path=None, code=errno.ENOSPC):
    """What audio-separator raises when the file at ``path`` doesn't fit. The split of the audio names no file."""
    cause = OSError(code, os.strerror(code))
    if path is None:
        return cause
    error = ExportError(f"Failed to publish audio output {path}")
    error.path, error.__cause__ = path, cause
    return error


@pytest.fixture(name="job")
def _job(tmp_path, monkeypatch):
    """A running task's folder, where the pieces go."""
    monkeypatch.setattr(config, "PERSISTENT_DIR", str(tmp_path))
    utils.THREAD_CONTEXT.reset()
    utils.THREAD_CONTEXT.task_id = TASK
    yield str(tmp_path / "tmp" / f"job_{TASK}")
    job_temp.remove_job_dir(config.PERSISTENT_DIR, TASK)
    utils.THREAD_CONTEXT.reset()


def _separate(error, folders):
    """One isolation whose first try fails with ``error``. Gives the result and the folders tried after it."""
    factory = mock.MagicMock()
    factory.return_value.separate.return_value = ["vocals.wav"]
    first = mock.MagicMock(output_dir=folders[0])
    first.separate.side_effect = error
    with (
        mock.patch.object(helpers, "_with_room", side_effect=lambda dirs, _path: dirs),
        mock.patch.object(helpers, "_initialize_chunk_tracking_context"),
        mock.patch.object(helpers, "_ensure_separator_permanent_patch"),
    ):
        try:
            result = helpers.separate_with_fallback(first, factory, "in.wav", hooks={"candidate_dirs_fn": lambda: folders})[0]
        except OSError as raised:
            result = raised
    return result, [call.args[0] for call in factory.call_args_list]


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
@pytest.mark.parametrize("piece", [None, "audio-separator-chunks-x/chunk_0000_(Vocals).wav"], ids=["split", "vocals of a piece"])
def test_a_full_folder_for_the_pieces_ends_the_tries(job, tmp_path, piece, code):
    """The next folder for the finished vocals isn't tried, and the error names the folder that was full."""
    raised, tried = _separate(_no_room(piece and os.path.join(job, piece), code), [str(tmp_path / "a"), str(tmp_path / "b")])
    assert not tried
    assert raised.errno == code
    assert raised.filename == (os.path.join(job, "audio-separator-chunks-x") if piece else job)


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
def test_a_full_folder_for_the_finished_vocals_still_tries_the_next(tmp_path, caplog, code):
    """The next folder can be another disk. The log names the full one, and a slash at its end changes nothing."""
    full, roomy = f"{tmp_path / 'a'}/", str(tmp_path / "b")
    assert _separate(_no_room(os.path.join(full, "in_(Vocals).wav"), code), [full, roomy]) == (["vocals.wav"], [roomy])
    assert f"No space left on {full} " in caplog.text


class CouldntEncodeError(Exception):
    """pydub's error for its failed ffmpeg call. It has no error number, only what ffmpeg printed."""


#: What ffmpeg 9.0.2 printed with /tmp full.
_FFMPEG_FULL = """Encoding failed. ffmpeg/avlib returned error code: 228

[aost#0:0/pcm_s16le @ 0x6389d05d35c0] Error submitting a packet to the muxer: No space left on device
[out#0/wav @ 0x6389d05d3240] Task finished with error code: -28 (No space left on device)
[out#0/wav @ 0x6389d05d3240] Error writing trailer: No space left on device
Conversion failed!
"""
#: And for other failures, with those words in a file's name and title.
_FFMPEG_OTHER = """Encoding failed. ffmpeg/avlib returned error code: 254

[in#0 @ 0x5b9b22c50580] Error opening input: Invalid data found when processing input
Error opening input file /w/No space left on device.mkv.
    title           : No space left on device
[out#0/wav @ 0x64029f3a36c0] Error opening output /w/film: No space left on device: No such file or directory
Error opening output file /w/film: No space left on device.
"""


def _export(target, step):
    """pydub's export of one stem, failing at ``step``: it leaves its temp files, and ffmpeg gives no error number."""
    data = tempfile.NamedTemporaryFile(mode="wb", delete=False)
    if step == "first file":
        raise _no_room()
    output = tempfile.NamedTemporaryFile(mode="w+b", delete=False)
    if step == "ffmpeg":
        raise CouldntEncodeError(_FFMPEG_FULL)
    raise OSError(errno.ENOSPC, f"No space left on device, copying {data.name} and {output.name} to {target}")


#: The same function in a module of pydub's name, as only pydub's own temp files are deleted.
_PYDUB_EXPORT = types.FunctionType(_export.__code__, {**globals(), "__name__": "pydub.audio_segment"})


@pytest.mark.parametrize(("step", "full"), [("first file", "system temp"), ("ffmpeg", "system temp"), ("copy", "finished vocals")])
def test_what_pydub_leaves_is_deleted_and_the_full_folder_is_named(tmp_path, monkeypatch, step, full):
    """Its temp files are in the system temp folder whatever the stem's folder is, so another one doesn't help when that is full."""
    temp, folders = tmp_path / "system", [str(tmp_path / "a"), str(tmp_path / "b")]
    temp.mkdir()
    other = temp / "tmpotherjob"
    other.write_bytes(b"x")
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    error = ExportError()
    try:
        _PYDUB_EXPORT(os.path.join(folders[0], "in_(Vocals).wav"), step)
    except (OSError, CouldntEncodeError) as cause:
        error = ExportError(f"Failed to publish audio output with pydub: {cause}")
        error.path, error.__cause__ = os.path.join(folders[0], "in_(Vocals).wav"), cause
    assert len(list(temp.iterdir())) > 1
    result, tried = _separate(error, folders)
    if full == "finished vocals":
        assert (result, tried) == (["vocals.wav"], [folders[1]])
    else:
        assert (result.errno, result.filename, tried) == (errno.ENOSPC, str(temp), [])
        assert stems.skip_if_disk_is_full(result)
        assert str(temp) in stems.take_isolation_skip()
    assert list(temp.iterdir()) == [other]


def test_a_temp_file_in_a_frame_that_is_not_pydubs_stays(tmp_path, monkeypatch):
    """A function of ours in the same traceback can hold the job's audio that way."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def ours():
        audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        _PYDUB_EXPORT(audio.name, "copy")

    with pytest.raises(OSError) as failure:
        ours()
    assert len(list(tmp_path.iterdir())) == 3
    assert stems.skip_if_disk_is_full(failure.value)
    stems.take_isolation_skip()
    assert [path.suffix for path in tmp_path.iterdir()] == [".wav"]


def test_ffmpegs_own_words_for_a_full_disk_are_read():
    """pydub gives no error number for its ffmpeg call, also not inside audio-separator's error."""
    error = ExportError(f"Failed to publish audio output with pydub: {_FFMPEG_FULL}")
    error.__cause__ = CouldntEncodeError(_FFMPEG_FULL)
    assert chunk_folder.full_disk_code(error) == errno.ENOSPC
    assert (
        chunk_folder.full_disk_code(CouldntEncodeError(_FFMPEG_FULL.replace("No space left on device", "Disk quota exceeded")))
        == errno.EDQUOT
    )


@pytest.mark.parametrize("error", [CouldntEncodeError(_FFMPEG_OTHER), OSError(errno.EIO, _FFMPEG_FULL), RuntimeError(_FFMPEG_FULL)])
def test_the_words_in_a_name_a_title_or_another_error_are_not_a_full_disk(error):
    """A film can be called that. An error with a number of its own, or not from pydub's ffmpeg call, isn't read as text."""
    assert chunk_folder.full_disk_code(error) is None


def _on_nvidia(errors):
    """An isolation in the worker process's own function, one error for each try. Gives its answer and the devices used."""
    manager, used = preprocessing.PreprocessingManager({"id": "cuda:0", "type": "CUDA", "name": "NVIDIA"}), []

    def fails(*_args, **_kwargs):
        used.append(manager._device_type)
        raise errors[len(used) - 1]

    with mock.patch.object(manager, "_run_preprocess_pipeline", fails), mock.patch.dict(preprocessing_worker._MANAGERS, {"h": manager}):
        events = list(preprocessing_worker._separate("h", "in.wav", force=True))
    return events[-1], used


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
def test_a_full_disk_on_nvidia_is_not_tried_again_on_the_cpu(code):
    """The worker still has the error number. Only the reason goes to the request, as text."""
    answer, used = _on_nvidia([OSError(code, os.strerror(code), "/data/tmp/job_1")] * 2)
    assert used == ["CUDA"]
    assert answer["path"] == "in.wav"
    assert answer["skipped"].startswith("the disk is full: ") and "/data/tmp/job_1" in answer["skipped"]


def test_another_error_on_nvidia_still_goes_to_the_cpu():
    """A failure of the card gets its CPU try, as before."""
    answer, used = _on_nvidia([RuntimeError("CUDA out of memory"), RuntimeError("no")])
    assert used == ["CUDA", "CPU"]
    assert answer["skipped"] == "separation failed (RuntimeError)"


def test_a_disk_that_is_full_for_the_cpu_try_is_given_as_the_reason():
    """The card failed for another reason, then the CPU try ran out of room."""
    answer, used = _on_nvidia([RuntimeError("CUDA out of memory"), OSError(errno.ENOSPC, "No space left on device", "/data/tmp/job_1")])
    assert used == ["CUDA", "CPU"]
    assert "/data/tmp/job_1" in answer["skipped"]


def test_the_job_finishes_with_its_lines_and_says_once_why(job, caplog):
    """The split doesn't fit: the request's own audio is transcribed, and one line names the folder."""
    manager = preprocessing.PreprocessingManager({"id": "CPU", "type": "CPU", "name": "CPU"})
    separator = mock.MagicMock(output_dir=str(helpers.CACHE_DIR))
    separator.separate.side_effect = _no_room()
    engine = mock.MagicMock(engine_type="INTEL-WHISPER")
    info = mock.MagicMock(language="en", language_probability=0.9, duration=10.0)
    engine.transcribe.return_value = ([mock.MagicMock(start=0.0, end=1.0, text=" Hello there")], info)
    model_manager.MODEL_POOL["CPU"] = engine
    with (
        mock.patch.object(config, "ENABLE_VOCAL_SEPARATION", True),
        mock.patch.object(preprocessing, "ort", mock.MagicMock(**{"get_available_providers.return_value": ["CPUExecutionProvider"]})),
        mock.patch.object(manager, "_init_separator", return_value=separator),
        mock.patch.object(preprocessing, "_lazy_import_separator", return_value=lambda **_kwargs: separator),
        mock.patch.object(utils, "prepare_for_uvr", side_effect=lambda path, **_kwargs: path),
        mock.patch.object(model_manager, "_resolve_preprocessor_for_unit", return_value=manager),
        mock.patch.object(model_manager.speech_check, "drop_unspoken_stock_phrases", side_effect=lambda segments, _path: segments),
    ):
        result = model_manager.run_transcription("test.wav", language="en", task="transcribe")
    assert [segment["text"] for segment in result["segments"]] == ["Hello there"]
    assert engine.transcribe.call_args.args[0] == "test.wav"
    lines = [record.getMessage() for record in caplog.records if "UVR" in record.getMessage() and record.levelname != "INFO"]
    assert len(lines) == 1 and "isolation was skipped (the disk is full: " in lines[0] and job in lines[0]


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_the_half_written_piece_is_closed_before_the_job_goes_on(tmp_path):
    """audio-separator deletes its pieces, but one still open in the failure's frames would keep its space."""
    piece, manager = tmp_path / "chunk_0001.wav", preprocessing.PreprocessingManager({"id": "CPU", "type": "CPU", "name": "CPU"})

    def split():
        handle = open(piece, "wb")
        try:
            handle.write(b"x")
            raise _no_room()
        except OSError as exc:
            error = exc  # keeps this frame, and the file in it, alive
            raise OSError(errno.ENOSPC, "No space left on device", str(tmp_path)) from error

    gc.disable()
    try:
        with pytest.raises(OSError) as failure:
            split()
        assert _is_open(piece)
        assert manager._handle_preprocess_error("in.wav", None, failure.value) == "in.wav"
        assert not _is_open(piece)
    finally:
        gc.enable()
        stems.take_isolation_skip()


def _is_open(path):
    links = [f"/proc/self/fd/{fd}" for fd in os.listdir("/proc/self/fd")]
    return str(path) in [os.readlink(link) for link in links if os.path.islink(link)]
