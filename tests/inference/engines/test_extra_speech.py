"""extra_speech: the regions SUNG_LINES_RECOVER adds to an engine's speech, and faster-whisper's VAD hook."""

import ast
import inspect
import logging
import sys
import textwrap
import threading
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

from modules.inference.engines import extra_speech


@pytest.fixture(autouse=True)
def _fresh_install():
    """Each test starts with the hook not installed and no regions set."""
    extra_speech._INSTALLED.clear()
    extra_speech._WARNED.clear()
    extra_speech._LOCAL.regions = None
    yield
    extra_speech._INSTALLED.clear()
    extra_speech._WARNED.clear()
    extra_speech._LOCAL.regions = None


@pytest.fixture(name="fw")
def _fake_faster_whisper():
    """A stand-in faster_whisper.transcribe whose VAD finds 1-2 s and 10-11 s (samples, 16 kHz)."""
    module = ModuleType("faster_whisper.transcribe")

    def get_speech_timestamps(_audio, _vad_options=None, _sampling_rate=16000, **_kwargs):
        """The library's own detector: two padded chunks."""
        return [{"start": 16000, "end": 32000}, {"start": 160000, "end": 176000}]

    module.get_speech_timestamps = get_speech_timestamps

    def wrap_patched_vad(wrap):
        """What the VAD module does: wrap the function it patches into faster-whisper, and patch it."""
        module.get_speech_timestamps = wrap(module.get_speech_timestamps)
        return True

    with (
        mock.patch.dict(sys.modules, {"faster_whisper.transcribe": module}),
        mock.patch("modules.inference.pipeline.vad.wrap_patched_vad", side_effect=wrap_patched_vad) as wrapping,
    ):
        module.wrapping = wrapping
        yield module


def test_take_removes_the_regions_from_the_call_and_joins_them():
    """Popped, sorted, overlaps merged, nonsense dropped; the rest of the call is untouched."""
    call = {
        "language": "en",
        extra_speech.KEY: [{"start": 5, "end": 7}, {"start": 1, "end": 3}, {"start": 6, "end": 9}, {"start": 4, "end": 4}],
    }
    assert extra_speech.take(call) == [{"start": 1.0, "end": 3.0}, {"start": 5.0, "end": 9.0}]
    assert call == {"language": "en"}


def test_take_without_regions_is_empty():
    """No key, or an empty list, is nothing to add."""
    assert not extra_speech.take({"language": "en"})
    assert not extra_speech.take({extra_speech.KEY: None})


def test_take_if_masked_drops_the_regions_without_a_mask():
    """vad_filter off: nothing is hidden, so nothing to add; the key goes either way."""
    call = {"vad_filter": False, extra_speech.KEY: [{"start": 1.0, "end": 2.0}]}
    assert not extra_speech.take_if_masked(call) and extra_speech.KEY not in call
    masked = {"vad_filter": True, extra_speech.KEY: [{"start": 1.0, "end": 2.0}]}
    assert extra_speech.take_if_masked(masked) == [{"start": 1.0, "end": 2.0}]


def test_joined_merges_touching_and_overlapping_spans():
    """Speech and extra become one sorted list."""
    speech = [{"start": 0.0, "end": 2.0}, {"start": 10.0, "end": 12.0}]
    extra = [{"start": 2.0, "end": 4.0}, {"start": 20.0, "end": 21.0}]
    assert extra_speech.joined(speech, extra) == [{"start": 0.0, "end": 4.0}, {"start": 10.0, "end": 12.0}, {"start": 20.0, "end": 21.0}]


def test_padded_widens_inside_the_audio():
    """Each side by the pad, clamped to the file, then joined."""
    regions = [{"start": 0.2, "end": 1.0}, {"start": 1.5, "end": 2.0}, {"start": 9.8, "end": 10.0}]
    assert extra_speech.padded(regions, 0.5, 10.0) == [{"start": 0.0, "end": 2.5}, {"start": 9.3, "end": 10.0}]


def test_shifted_moves_the_regions_onto_a_slice_of_the_file():
    """A resume on a slice from 100 s: earlier regions go, one straddling it starts at 0."""
    call = {
        "language": "en",
        extra_speech.KEY: [{"start": 10.0, "end": 20.0}, {"start": 95.0, "end": 105.0}, {"start": 150.0, "end": 160.0}],
    }
    moved = extra_speech.shifted(call, 100.0)
    assert moved[extra_speech.KEY] == [{"start": 0.0, "end": 5.0}, {"start": 50.0, "end": 60.0}]
    assert moved["language"] == "en" and call[extra_speech.KEY][0] == {"start": 10.0, "end": 20.0}


def test_shifted_without_regions_is_the_same_call():
    """Nothing to move: the call object itself comes back."""
    call = {"language": "en"}
    assert extra_speech.shifted(call, 100.0) is call


def test_in_samples_joins_extra_seconds_padded_like_the_library_pads():
    """Chunks 1-2 s and 10-11 s, extra 2.2-3 s padded by 400 ms: the first chunk grows; the last extra is clamped."""
    found = [{"start": 16000, "end": 32000}, {"start": 160000, "end": 176000}]
    extra = [{"start": 2.2, "end": 3.0}, {"start": 11.9, "end": 12.5}]
    out = extra_speech.in_samples(found, extra, pad_ms=400, total=12 * 16000)
    assert out == [{"start": 16000, "end": 54400}, {"start": 160000, "end": 176000}, {"start": 184000, "end": 192000}]


def test_the_faster_whisper_hook_adds_the_regions_while_open(fw):
    """Inside the block the library's VAD also returns the regions, padded by its own speech pad."""
    original = fw.get_speech_timestamps
    with extra_speech.faster_whisper_vad([{"start": 5.0, "end": 6.0}]):
        inside = fw.get_speech_timestamps([0.0] * (20 * 16000), SimpleNamespace(speech_pad_ms=200))
    outside = fw.get_speech_timestamps([0.0] * (20 * 16000), SimpleNamespace(speech_pad_ms=200))
    assert inside == [{"start": 16000, "end": 32000}, {"start": 76800, "end": 99200}, {"start": 160000, "end": 176000}]
    assert outside == original([0.0])
    assert fw.get_speech_timestamps is not original


def test_the_hook_is_installed_once(fw):
    """Opening it again doesn't wrap the wrapper: the VAD module is asked once."""
    with extra_speech.faster_whisper_vad([{"start": 5.0, "end": 6.0}]):
        first = fw.get_speech_timestamps
    with extra_speech.faster_whisper_vad([{"start": 5.0, "end": 6.0}]):
        assert fw.get_speech_timestamps is first
    assert fw.wrapping.call_count == 1


def test_without_the_vad_modules_patch_nothing_is_added(fw):
    """The VAD module couldn't wrap (no faster-whisper VAD loaded): the call goes on without regions."""
    fw.wrapping.side_effect = lambda wrap: False
    with extra_speech.faster_whisper_vad([{"start": 5.0, "end": 6.0}]):
        assert getattr(extra_speech._LOCAL, "regions", None) is None


def test_no_regions_never_touches_faster_whisper():
    """Nothing to add: the library isn't even imported."""
    with mock.patch.object(extra_speech.importlib, "import_module", side_effect=AssertionError("must not import")):
        with extra_speech.faster_whisper_vad([]):
            pass


def test_another_thread_sees_the_library_as_it_is(fw):
    """The regions are per thread: a decode running alongside is untouched."""
    seen = {}
    with extra_speech.faster_whisper_vad([{"start": 5.0, "end": 6.0}]):
        worker = threading.Thread(target=lambda: seen.update(chunks=fw.get_speech_timestamps([0.0] * (20 * 16000))))
        worker.start()
        worker.join()
    assert seen["chunks"] == [{"start": 16000, "end": 32000}, {"start": 160000, "end": 176000}]


def test_the_regions_are_cleared_when_the_block_raises(fw):
    """A failed transcribe doesn't leave regions behind for the next call."""
    with pytest.raises(RuntimeError):
        with extra_speech.faster_whisper_vad([{"start": 5.0, "end": 6.0}]):
            raise RuntimeError("decode failed")
    assert fw.get_speech_timestamps([0.0] * (20 * 16000)) == [{"start": 16000, "end": 32000}, {"start": 160000, "end": 176000}]


def test_a_faster_whisper_without_the_vad_hook_warns_once_and_decodes_as_before(caplog):
    """A library update that moved get_speech_timestamps: one WARNING, and the call goes on without regions."""
    moved = ModuleType("faster_whisper.transcribe")
    with mock.patch.dict(sys.modules, {"faster_whisper.transcribe": moved}), caplog.at_level(logging.WARNING):
        for _ in range(2):
            with extra_speech.faster_whisper_vad([{"start": 5.0, "end": 6.0}]):
                assert getattr(extra_speech._LOCAL, "regions", None) is None
        assert extra_speech.faster_whisper_reachable() is False
    assert caplog.text.count("SUNG_LINES_RECOVER and SUNG_LINES_RECOVER_SPEECH can't reach faster-whisper's VAD") == 1


def test_a_missing_faster_whisper_is_simply_unreachable():
    """No library at all (an Intel-only worker): no warning, nothing to install."""
    with mock.patch.object(extra_speech.importlib, "import_module", side_effect=ImportError("no faster_whisper")):
        assert extra_speech.faster_whisper_reachable() is False


def test_the_installed_faster_whisper_still_calls_its_vad_through_the_module():
    """Against the real library, where installed: transcribe calls the module-level get_speech_timestamps by name."""
    real = pytest.importorskip("faster_whisper.transcribe")
    tree = ast.parse(textwrap.dedent(inspect.getsource(real.WhisperModel.transcribe)))
    called = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert callable(real.get_speech_timestamps) and "get_speech_timestamps" in called
