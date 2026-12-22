"""The idle unload against a request that arrives as its timer fires, when the timer can no longer be cancelled."""

import threading
from unittest import mock

import pytest

from modules.inference import scheduler
from modules.inference.runtime import concurrency, model_manager

UNIT = {"id": "CPU", "type": "CPU", "name": "Host CPU"}


@pytest.fixture(autouse=True)
def _one_unit(monkeypatch):
    """A host with one unit, no idle timer left behind and no real workers or memory probes."""
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [UNIT])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    monkeypatch.setattr(model_manager, "_shutdown_isolated_workers", mock.Mock())
    monkeypatch.setattr(model_manager, "_run_garbage_collection_and_reclamation", mock.Mock())
    monkeypatch.setattr("modules.core.config.MODEL_IDLE_TIMEOUT", 0)
    yield
    model_manager.cancel_idle_cleanup()


def test_a_fired_timer_leaves_a_running_requests_model_alone(monkeypatch):
    """The request cancelled a timer that had already fired: its engine was unloaded and its worker killed."""
    kill_workers = mock.Mock()
    monkeypatch.setattr(model_manager, "_shutdown_isolated_workers", kill_workers)
    model_manager.MODEL_POOL["CPU"] = engine = mock.MagicMock()
    model_manager.increment_active_session()

    model_manager._run_idle_cleanup()

    engine.unload.assert_not_called()
    assert model_manager.MODEL_POOL["CPU"] is engine
    kill_workers.assert_not_called()


@pytest.mark.parametrize("loaded", [True, False], ids=["model loaded", "pool empty"])
def test_a_request_during_the_unload_gets_a_fresh_model(monkeypatch, loaded):
    """It waits for the unload and loads its own engine, never the one going away, and neither blocks the other for good."""
    old, fresh = mock.MagicMock(name="old"), mock.MagicMock(name="fresh")
    if loaded:
        model_manager.MODEL_POOL["CPU"] = old
    unloading, holds_unit, used = threading.Event(), threading.Event(), []

    def _slow_probe():
        """Between the pool lock and the engines: hold the unload here until the request has its unit."""
        unloading.set()
        holds_unit.wait(5)
        return {}

    def _request():
        model_manager.increment_active_session()
        with model_manager.model_lock_ctx() as (model, _):
            used.append(model)

    real_setup = concurrency._initialize_unit_model_and_preprocessor

    def _setup(unit):
        holds_unit.set()
        return real_setup(unit)

    monkeypatch.setattr(model_manager, "_read_reclamation_memory_snapshot", _slow_probe)
    monkeypatch.setattr(concurrency, "_initialize_unit_model_and_preprocessor", _setup)
    monkeypatch.setattr(model_manager, "_build_engine", lambda *_: fresh)

    threads = [threading.Thread(target=model_manager.unload_models, daemon=True), threading.Thread(target=_request, daemon=True)]
    threads[0].start()
    assert unloading.wait(5)
    threads[1].start()
    for thread in threads:
        thread.join(5)

    assert not any(thread.is_alive() for thread in threads), "the unload and the request wait for each other"
    assert used == [fresh]
