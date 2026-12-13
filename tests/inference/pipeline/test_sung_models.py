"""sung_models: the two SUNG_LINES models are fetched once, loaded once, and dropped on unload."""

import threading
from unittest import mock

import pytest

from modules.core import model_provisioning
from modules.inference.pipeline import sung_models
from modules.inference.runtime import model_lifecycle


@pytest.fixture(autouse=True)
def _fresh():
    sung_models.unload()
    sung_models.forget_failures()
    with mock.patch.object(sung_models.config, "OV_CACHE_DIR", "/cache", create=True):
        yield
    sung_models.unload()
    sung_models.forget_failures()


def test_the_tagger_is_provisioned_then_loaded_once():
    """The pinned file is ensured, then read; a second call reuses the arrays."""
    with (
        mock.patch.object(model_provisioning, "ensure_pinned_file", return_value=True) as ensure,
        mock.patch.object(sung_models.sound_tagger, "load_weights", return_value={"fc1.bias": 1}) as load,
    ):
        assert sung_models.tagger_weights() is sung_models.tagger_weights()
    ensure.assert_called_once_with("/cache/sung_models", model_provisioning.SUNG_TAGGER)
    load.assert_called_once_with("/cache/sung_models/MobileNetV2_mAP=0.383.pth")


def test_the_voice_model_is_provisioned_then_opened_once():
    """The pinned file is ensured, then opened; a second call reuses the session."""
    with (
        mock.patch.object(model_provisioning, "ensure_pinned_file", return_value=True) as ensure,
        mock.patch.object(sung_models.voice_embedder, "open_session", return_value=object()) as opened,
    ):
        assert sung_models.voice_session() is sung_models.voice_session()
    ensure.assert_called_once_with("/cache/sung_models", model_provisioning.SUNG_VOICE)
    opened.assert_called_once_with("/cache/sung_models/voxceleb_resnet34_LM.onnx")


def test_a_failed_download_is_not_tried_again_for_ten_minutes():
    """During an outage the second request gives up at once instead of waiting through its own attempts."""
    clock = [1000.0]
    with (
        mock.patch.object(sung_models.time, "monotonic", side_effect=lambda: clock[0]),
        mock.patch.object(model_provisioning, "ensure_pinned_file", side_effect=[False, True]) as ensure,
        mock.patch.object(sung_models.sound_tagger, "load_weights", return_value={"ok": 1}) as load,
    ):
        with pytest.raises(RuntimeError, match="MobileNetV2.* could not be provisioned$"):
            sung_models.tagger_weights()
        clock[0] += 599.0
        with pytest.raises(RuntimeError, match="not trying again for 600 s after a failure"):
            sung_models.tagger_weights()
        assert ensure.call_count == 1
        clock[0] += 2.0
        assert sung_models.tagger_weights() == {"ok": 1}
    assert ensure.call_count == 2 and load.call_count == 1


def test_one_models_failure_does_not_hold_back_the_other():
    """The tagger's download failed; the voice model is still fetched."""
    with (
        mock.patch.object(model_provisioning, "ensure_pinned_file", side_effect=[False, True]),
        mock.patch.object(sung_models.voice_embedder, "open_session", return_value="session"),
    ):
        with pytest.raises(RuntimeError):
            sung_models.tagger_weights()
        assert sung_models.voice_session() == "session"


def test_forgetting_failures_lets_the_next_request_try_again():
    """forget_failures clears the wait."""
    with (
        mock.patch.object(model_provisioning, "ensure_pinned_file", side_effect=[False, True]),
        mock.patch.object(sung_models.sound_tagger, "load_weights", return_value={"ok": 1}),
    ):
        with pytest.raises(RuntimeError):
            sung_models.tagger_weights()
        sung_models.forget_failures()
        assert sung_models.tagger_weights() == {"ok": 1}


def test_unload_drops_both_so_the_next_request_loads_them_again():
    """After unload the tagger's arrays are read again and the voice session is opened again."""
    with (
        mock.patch.object(model_provisioning, "ensure_pinned_file", return_value=True),
        mock.patch.object(sung_models.sound_tagger, "load_weights", side_effect=[{"n": 1}, {"n": 2}]) as load,
        mock.patch.object(sung_models.voice_embedder, "open_session", side_effect=[object(), object()]) as opened,
    ):
        weights, session = sung_models.tagger_weights(), sung_models.voice_session()
        sung_models.unload()
        assert sung_models.tagger_weights() is not weights
        assert sung_models.voice_session() is not session
    assert load.call_count == 2 and opened.call_count == 2


def test_unload_does_not_wait_for_a_download_in_flight():
    """The engine pool unloads under its own lock; a first-use download must not hold it up."""
    started, release = threading.Event(), threading.Event()

    def slow_download(_target_dir, _asset):
        started.set()
        return release.wait(5.0)

    with (
        mock.patch.object(model_provisioning, "ensure_pinned_file", side_effect=slow_download),
        mock.patch.object(sung_models.sound_tagger, "load_weights", return_value={"n": 1}),
    ):
        loader = threading.Thread(target=sung_models.tagger_weights)
        loader.start()
        assert started.wait(5.0)
        unloader = threading.Thread(target=sung_models.unload)
        unloader.start()
        unloader.join(2.0)
        finished_while_downloading = not unloader.is_alive()
        release.set()
        loader.join(5.0)
    assert finished_while_downloading


def test_two_requests_for_the_same_model_load_it_once():
    """The second arrives while the first is still loading, waits for it, and gets the same arrays."""
    loading, release = threading.Event(), threading.Event()
    results = []

    def slow_load(_path):
        loading.set()
        release.wait(5.0)
        return {"n": 1}

    def request():
        results.append(sung_models.tagger_weights())

    with (
        mock.patch.object(model_provisioning, "ensure_pinned_file", return_value=True) as ensure,
        mock.patch.object(sung_models.sound_tagger, "load_weights", side_effect=slow_load) as load,
    ):
        first = threading.Thread(target=request)
        first.start()
        assert loading.wait(5.0)
        second = threading.Thread(target=request)
        second.start()
        second.join(0.3)
        waited_for_the_first = second.is_alive() and not results
        release.set()
        first.join(5.0)
        second.join(5.0)
    assert waited_for_the_first
    assert ensure.call_count == 1 and load.call_count == 1
    assert len(results) == 2 and results[0] is results[1]


def test_a_load_under_way_when_the_models_are_unloaded_is_not_kept():
    """The request that asked still gets its model, but the unload wins: the next request loads again."""
    loading, release = threading.Event(), threading.Event()
    results = []

    def slow_load(_path):
        loading.set()
        release.wait(5.0)
        return {"n": len(results) + 1}

    with (
        mock.patch.object(model_provisioning, "ensure_pinned_file", return_value=True),
        mock.patch.object(sung_models.sound_tagger, "load_weights", side_effect=slow_load) as load,
    ):
        first = threading.Thread(target=lambda: results.append(sung_models.tagger_weights()))
        first.start()
        assert loading.wait(5.0)
        sung_models.unload()
        release.set()
        first.join(5.0)
        assert results == [{"n": 1}]
        assert sung_models.tagger_weights() == {"n": 2}
    assert load.call_count == 2


def test_unloading_the_engines_unloads_these_too():
    """model_lifecycle clears them with the preprocessing models."""
    with mock.patch.object(sung_models, "unload") as unload:
        assert model_lifecycle._clear_uvr_models({}) == 0
    unload.assert_called_once_with()
