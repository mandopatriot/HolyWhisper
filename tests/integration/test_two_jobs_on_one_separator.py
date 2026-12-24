"""Two jobs at one unit's separator, on the processor, in the server's own process. A film that only looks whether it has to pause
lets the separator go for a moment and keeps its place on the processor. A job that takes the separator then waits for that place."""

import sys
import threading

import pytest

from modules.core import cpu_place
from modules.inference import scheduler
from modules.inference.pipeline import preprocessing
from modules.inference.runtime import concurrency
from tests.inference.pipeline import failing_separator
from tests.polling_helpers import poll_until

HOST = {"id": "CPU", "type": "CPU", "name": "Host CPU"}


@pytest.fixture(name="places")
def fixture_places(monkeypatch):
    """One place on the processor, as is the default there."""
    lock = threading.Lock()
    monkeypatch.setattr(cpu_place, "_CPU_LOCK", lock)
    return lock


@pytest.fixture(name="manager")
def fixture_manager(monkeypatch):
    """The unit's real separator manager with a stand-in for the library, in the server's own process."""
    failing_separator.install(monkeypatch.setattr, lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    monkeypatch.setattr(preprocessing.config, "ISOLATE_PREPROCESSING", False)
    return preprocessing.create_manager(HOST)


def test_a_film_that_goes_on_doesnt_wait_for_a_job_that_waits_for_it(manager, places, tmp_path):
    """The second job takes the separator while the film looks for a pause and finds none."""
    film, clip = tmp_path / "film.wav", tmp_path / "clip.wav"
    film.write_bytes(b"RIFF")
    clip.write_bytes(b"RIFF")
    second = threading.Thread(target=manager.preprocess_audio, args=(str(clip),), kwargs={"force": True}, daemon=True)

    def _looks_for_a_pause():
        if not second.ident and places.locked():
            second.start()
            assert poll_until(manager.lock.locked, 10)

    wishes = {"force": True, "yield_cb": _looks_for_a_pause}
    first = threading.Thread(target=manager.preprocess_audio, args=(str(film),), kwargs=wishes, daemon=True)
    first.start()
    first.join(15)
    second.join(5)
    assert (first.is_alive(), second.is_alive()) == (False, False)


def test_a_film_whose_pause_is_taken_back_doesnt_leave_its_unit_to_others(monkeypatch):
    """The question found another unit just when the film had seen its request. The film goes on, so nobody may borrow its unit."""
    events = {name: threading.Event() for name in ("pause_requested", "resume_event", "pause_confirmed")}
    sync = scheduler.STATE.unit_sync.setdefault("CPU", events)
    sync["resume_event"].set()
    scheduler.STATE.preemptible_units.discard("CPU")
    scheduler.STATE.unit_priority_requests = {"CPU": 1}
    monkeypatch.setattr(concurrency, "_get_current_task_info", lambda: ("film", 1, "CPU", "active", False, {}))
    scheduler._request_pause_for_target("CPU")
    lend = cpu_place.lend
    monkeypatch.setattr(cpu_place, "lend", lambda: (lend(), scheduler.release_unit_preemption_hold("CPU")))
    concurrency._check_preemption()
    assert "CPU" not in scheduler.STATE.preemptible_units
