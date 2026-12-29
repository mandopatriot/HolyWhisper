"""translation_swap: a translate request on a turbo unit runs on large-v3, and the unit goes back to turbo."""

from unittest import mock

import pytest

from modules.inference.runtime import translation_swap

UNIT = {"id": "GPU.0", "type": "GPU", "name": "Intel GPU"}


class _Engine:
    """An engine that records unloads."""

    def __init__(self, name):
        self.name = name
        self.unloaded = 0

    def unload(self):
        """Count the unload."""
        self.unloaded += 1


@pytest.fixture(name="deployment")
def fixture_deployment(monkeypatch, tmp_path):
    """A unit on INTEL-WHISPER whose weights are turbo, with provisioning that succeeds."""
    monkeypatch.delenv("TRANSLATE_WITH_LARGE_V3", raising=False)
    monkeypatch.setattr(translation_swap.config, "OV_CACHE_DIR", str(tmp_path), raising=False)
    monkeypatch.setattr(translation_swap.config, "engine_for_unit", lambda unit: "INTEL-WHISPER")
    monkeypatch.setattr(translation_swap.config, "model_id_for_engine", lambda engine: "/m/whisper-openvino-turbo")
    provision = mock.Mock(return_value=True)
    monkeypatch.setattr(translation_swap.model_provisioning, "ensure_openvino_whisper", provision)
    return {"cache": tmp_path, "provision": provision}


def _run(task, build=None, restore=None, model=None):
    model = model or _Engine("turbo")
    build = build or mock.Mock(side_effect=lambda engine, path, unit: _Engine("large-v3"))
    restore = restore or mock.Mock()
    with translation_swap.for_task(model, UNIT, task, build=build, restore=restore) as used:
        seen = used
    return model, seen, build, restore


@pytest.mark.usefixtures("deployment")
@pytest.mark.parametrize("task", ["transcribe", None, ""])
def test_a_transcription_keeps_the_units_engine(task):
    """Only translation swaps."""
    model, seen, build, restore = _run(task)
    assert seen is model and model.unloaded == 0
    build.assert_not_called()
    restore.assert_not_called()


def test_a_translation_on_turbo_runs_on_large_v3_and_comes_back(deployment):
    """Turbo unloads first (before large-v3 is built), large-v3 serves the request, then turbo is restored."""
    model = _Engine("turbo")

    def build_after_unload(engine, path, unit):
        assert model.unloaded == 1, "turbo must be unloaded before large-v3 is built"
        return _Engine("large-v3")

    model, seen, build, restore = _run(" Translate ", build=mock.Mock(side_effect=build_after_unload), model=model)
    large_v3 = str(deployment["cache"] / "whisper-openvino")
    deployment["provision"].assert_called_once_with(large_v3)
    build.assert_called_once_with("INTEL-WHISPER", large_v3, UNIT)
    assert seen.name == "large-v3" and seen.unloaded == 1
    assert model.unloaded == 1
    restore.assert_called_once_with(UNIT)


def test_the_unit_is_restored_when_the_decode_fails(deployment):
    """A failed translation still leaves the unit on turbo."""
    restore = mock.Mock()
    swapped = _Engine("large-v3")
    with pytest.raises(RuntimeError, match="decode failed"):
        with translation_swap.for_task(_Engine("turbo"), UNIT, "translate", build=lambda *a: swapped, restore=restore):
            raise RuntimeError("decode failed")
    assert swapped.unloaded == 1
    restore.assert_called_once_with(UNIT)
    assert deployment["provision"].called


def test_large_v3_that_cant_be_fetched_fails_before_turbo_unloads(deployment):
    """No download, no swap: turbo stays loaded and the request fails with the reason."""
    deployment["provision"].return_value = False
    model = _Engine("turbo")
    with pytest.raises(RuntimeError, match="could not be downloaded"):
        _run("translate", model=model)
    assert model.unloaded == 0


@pytest.mark.usefixtures("deployment")
@pytest.mark.parametrize("folder", ["whisper-openvino", "whisper-openvino-medium"])
def test_large_v3_and_medium_are_never_swapped(monkeypatch, folder):
    """A unit already on weights that can translate does it as it is."""
    monkeypatch.setattr(translation_swap.config, "model_id_for_engine", lambda engine: f"/m/{folder}")
    model, seen, build, _ = _run("translate")
    assert seen is model
    build.assert_not_called()


@pytest.mark.usefixtures("deployment")
def test_the_swap_can_be_turned_off(monkeypatch):
    """TRANSLATE_WITH_LARGE_V3=false keeps turbo (the guard then refuses the request)."""
    monkeypatch.setenv("TRANSLATE_WITH_LARGE_V3", "false")
    model, seen, build, _ = _run("translate")
    assert seen is model
    build.assert_not_called()


def test_faster_whisper_on_the_cpu_swaps_to_its_ctranslate2_large_v3(deployment, monkeypatch):
    """The CPU default (faster-whisper turbo) swaps to large-v3's CTranslate2 weights."""
    monkeypatch.setattr(translation_swap.config, "engine_for_unit", lambda unit: "FASTER-WHISPER")
    monkeypatch.setattr(translation_swap.config, "model_id_for_engine", lambda engine: "/m/whisper-turbo")
    ct2 = mock.Mock(return_value=True)
    monkeypatch.setattr(translation_swap.model_provisioning, "ensure_ct2_whisper", ct2)
    _, _, build, _ = _run("translate")
    path = str(deployment["cache"] / "whisper")
    ct2.assert_called_once_with(path, "Systran/faster-whisper-large-v3")
    build.assert_called_once_with("FASTER-WHISPER", path, UNIT)


@pytest.mark.usefixtures("deployment")
def test_an_engine_without_a_swap_is_left_alone(monkeypatch):
    """PARAKEET has no large-v3 to swap to: the guard decides instead."""
    monkeypatch.setattr(translation_swap.config, "engine_for_unit", lambda unit: "PARAKEET")
    monkeypatch.setattr(translation_swap.config, "model_id_for_engine", lambda engine: "large-v3-turbo")
    assert not translation_swap.swappable("PARAKEET", "large-v3-turbo")
    model, seen, _, _ = _run("translate")
    assert seen is model


def test_for_unit_restores_only_the_engine(deployment, monkeypatch):
    """The unit is found by id; the pooled turbo is unloaded, rebuilt into MODEL_POOL, and the preprocessor is left as it is."""
    monkeypatch.setattr(translation_swap.config, "HARDWARE_UNITS", [UNIT], raising=False)
    manager = mock.MagicMock()
    preprocessor = object()
    pooled = _Engine("turbo")
    manager.MODEL_POOL, manager.PREPROCESSOR_POOL = {"GPU.0": pooled}, {"GPU.0": preprocessor}
    built = []

    def build(engine, path, unit):
        built.append((engine, path, unit))
        return _Engine(path)

    with mock.patch.object(translation_swap.importlib, "import_module", return_value=manager):
        with translation_swap.for_unit(manager.MODEL_POOL["GPU.0"], "GPU.0", "translate", build) as engine:
            assert engine.name.endswith("whisper-openvino")
            assert pooled.unloaded == 1, "the pooled turbo engine itself is unloaded"
    assert all(b[2] is UNIT for b in built), "the configured unit object is passed through"
    assert built[-1][:2] == ("INTEL-WHISPER", "/m/whisper-openvino-turbo")
    assert manager.MODEL_POOL["GPU.0"].name == "/m/whisper-openvino-turbo"
    assert manager.PREPROCESSOR_POOL["GPU.0"] is preprocessor
    manager.init_unit.assert_not_called()


def test_faster_whisper_large_v3_uses_its_own_speech_threshold(deployment, monkeypatch):
    """Under the CPU turbo default (0.3), the swapped large-v3 request uses VAD_THRESHOLD, and 0.3 comes back after."""
    monkeypatch.setattr(translation_swap.config, "engine_for_unit", lambda unit: "FASTER-WHISPER")
    monkeypatch.setattr(translation_swap.config, "model_id_for_engine", lambda engine: "/m/whisper-turbo")
    monkeypatch.setattr(translation_swap.config, "VAD_THRESHOLD", 0.5, raising=False)
    monkeypatch.setattr(translation_swap.model_provisioning, "ensure_ct2_whisper", mock.Mock(return_value=True))
    monkeypatch.setattr(translation_swap.utils.THREAD_CONTEXT, "vad_threshold", 0.3, raising=False)
    with translation_swap.for_task(_Engine("turbo"), UNIT, "translate", build=lambda *a: _Engine("large-v3"), restore=mock.Mock()):
        assert translation_swap.utils.THREAD_CONTEXT.vad_threshold == 0.5
    assert translation_swap.utils.THREAD_CONTEXT.vad_threshold == 0.3


def test_intel_keeps_its_speech_threshold(deployment, monkeypatch):
    """INTEL_VAD_THRESHOLD applies to either model, so the swap leaves it."""
    monkeypatch.setattr(translation_swap.utils.THREAD_CONTEXT, "vad_threshold", 0.3, raising=False)
    with translation_swap.for_task(_Engine("turbo"), UNIT, "translate", build=lambda *a: _Engine("large-v3"), restore=mock.Mock()):
        assert translation_swap.utils.THREAD_CONTEXT.vad_threshold == 0.3


def test_a_failing_unload_still_restores(deployment):
    """An exception while unloading large-v3 doesn't skip the restore."""
    restore = mock.Mock()

    class _Broken(_Engine):
        def unload(self):
            raise RuntimeError("unload failed")

    with pytest.raises(RuntimeError, match="unload failed"):
        with translation_swap.for_task(_Engine("turbo"), UNIT, "translate", build=lambda *a: _Broken("large-v3"), restore=restore):
            pass
    restore.assert_called_once_with(UNIT)
    assert deployment["provision"].called


def test_a_failed_restore_leaves_no_engine_in_the_pool(deployment, monkeypatch):
    """turbo that fails to rebuild: the unit's entry is gone (the next request initialises it) and the failure is recorded."""
    monkeypatch.setattr(translation_swap.config, "HARDWARE_UNITS", [UNIT], raising=False)
    manager = mock.MagicMock()
    manager.MODEL_POOL = {"GPU.0": "turbo"}

    def build(engine, path, unit):
        if path.endswith("turbo"):
            raise RuntimeError("no room")
        return _Engine(path)

    with (
        mock.patch.object(translation_swap.importlib, "import_module", return_value=manager),
        mock.patch.object(translation_swap.init_failures, "record_init_failure") as recorded,
    ):
        with translation_swap.for_unit(_Engine("turbo"), "GPU.0", "translate", build):
            pass
    assert "GPU.0" not in manager.MODEL_POOL
    recorded.assert_called_once()
    assert deployment["provision"].called


def test_large_v3_is_fetched_one_request_at_a_time(deployment):
    """Two units translating at once don't write the shared cache together."""
    inside = []

    def provision(path):
        acquired = translation_swap._PROVISION_LOCK.acquire(blocking=False)
        if acquired:  # release before failing, so a broken lock can't hang later tests
            translation_swap._PROVISION_LOCK.release()
        assert not acquired, "the download must hold the lock"
        inside.append(path)
        return True

    deployment["provision"].side_effect = provision
    assert translation_swap._provision("INTEL-WHISPER", "/cache/whisper-openvino")
    assert inside == ["/cache/whisper-openvino"]


def test_swap_builds_take_the_build_lock(deployment):
    """Both the large-v3 build and turbo's rebuild run under _BUILD_LOCK, released afterwards."""
    held = []

    def build(engine, path, unit):
        acquired = translation_swap._BUILD_LOCK.acquire(blocking=False)
        if acquired:
            translation_swap._BUILD_LOCK.release()
        held.append(not acquired)
        return _Engine(path)

    with translation_swap.for_task(
        _Engine("turbo"),
        UNIT,
        "translate",
        build=build,
        restore=lambda unit: translation_swap._built(build, "INTEL-WHISPER", "/m/turbo", unit),
    ):
        pass
    assert held == [True, True]
    assert translation_swap._BUILD_LOCK.acquire(blocking=False)
    translation_swap._BUILD_LOCK.release()
