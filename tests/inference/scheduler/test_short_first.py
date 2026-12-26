"""SHORT_REQUESTS_FIRST: short requests go ahead of waiting films, and never so many that a film starves."""

import importlib
import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config_short_first, utils
from modules.inference import scheduler
from modules.inference.runtime import concurrency, model_manager
from modules.inference.scheduler import ordering
from tests.polling_helpers import poll_until


@pytest.fixture(name="line")
def _line():
    """A scheduler with jobs in line. ``serve`` gives the free unit to the one that's next."""
    state = scheduler.SchedulerState()

    def _add(name, status="queued", **fields):
        state.task_registry[name] = {"status": status, **fields}
        state.task_arrival_order[name] = len(state.task_arrival_order)

    def _serve():
        (name,) = [name for name in state.task_registry if not ordering.has_earlier_task(state, name, False)]
        ordering.note_start(state, name)
        del state.task_registry[name]
        return name

    return SimpleNamespace(state=state, add=_add, serve=_serve)


def test_a_film_starts_after_three_however_many_come(line):
    """Short requests that never stop coming pass each film three times. The films keep their order."""
    line.add("film 1")
    line.add("film 2")
    served = []
    for number in range(9):
        line.add(f"short {number}", short=True)
        served.append(line.serve())
    assert served == ["short 0", "short 1", "short 2", "film 1", "short 3", "short 4", "short 5", "film 2", "short 6"]


def test_only_passing_a_film_counts(line):
    """After hours of short requests alone, a film that comes in is still passed."""
    for number in range(5):
        line.add(f"short {number}", short=True)
        line.serve()
    line.add("film")
    line.add("short", short=True)
    assert line.serve() == "short"


def test_a_detection_neither_waits_nor_counts(line):
    """The detections have a line of their own, and one that starts doesn't end the count."""
    line.add("film")
    line.add("detection", is_priority=True)
    line.state.short_passed.add("short")
    assert not ordering.has_earlier_task(line.state, "detection")
    ordering.note_start(line.state, "detection")
    assert line.state.short_passed == {"short"}


def test_exactly_one_job_is_next_whatever_is_in_line(line):
    """None would mean jobs that wait for each other, two that both take the last unit. ``serve`` checks it."""
    pick = random.Random(1222)
    for _ in range(500):
        for name in range(pick.randrange(1, 7)):
            line.add(name, pick.choice(["initializing", "queued"]), short=pick.random() < 0.5)
        line.state.task_arrival_order.update({name: pick.randrange(4) for name in line.state.task_registry})
        while line.state.task_registry:
            line.serve()


def test_a_short_request_without_a_language_keeps_its_place(line):
    """It takes a unit to detect the language and again to transcribe. No film gets in between."""
    line.add("film")
    line.add("short", "initializing", short=True)  # what giving the unit back leaves inside takes_unit_again
    assert ordering.has_earlier_task(line.state, "film", False)
    line.state.short_passed.update({"short", "gone 1", "gone 2"})  # also as the third in a row, when it has counted already
    assert ordering.has_earlier_task(line.state, "film", False)
    assert not ordering.has_earlier_task(line.state, "short", False)


def test_jobs_that_wait_for_a_real_unit_take_it_in_this_order(monkeypatch):
    """A film and four short requests wait for the one unit, each in its own thread."""
    monkeypatch.setattr("modules.core.config.HARDWARE_UNITS", [{"id": "CPU", "type": "CPU", "name": "Host CPU"}])
    monkeypatch.setattr(scheduler, "STATE", scheduler.SchedulerState())
    monkeypatch.setattr(scheduler.history_manager, "log_completed_task", lambda task: None)
    monkeypatch.setattr(model_manager, "MODEL_POOL", {"CPU": mock.Mock()})
    monkeypatch.setattr(model_manager, "PREPROCESSOR_POOL", {"CPU": mock.Mock()})
    order = []

    def _job(name):
        utils.THREAD_CONTEXT.reset()
        with scheduler.early_task_registration(filename=name):
            scheduler.update_task_metadata(short=name != "film")
            with concurrency.model_lock_ctx():
                order.append(name)

    with ThreadPoolExecutor() as pool:
        scheduler.STATE.model_lock.acquire()  # the unit is taken until all of them wait
        for number, name in enumerate(["film", "short 1", "short 2", "short 3", "short 4"], 1):
            pool.submit(_job, name)
            assert poll_until(lambda waiting=number: scheduler.STATE.queued_sessions == waiting, timeout=20)
        scheduler.STATE.model_lock.release()
        assert poll_until(lambda: len(order) == 5, timeout=20)
    assert order == ["short 1", "short 2", "short 3", "film", "short 4"]


@pytest.mark.parametrize(
    ("value", "mode", "warns"),
    [("queue", "queue", False), ("Off", "off", False), ("", "queue", False), ("interrupt", "queue", True)]
    + [(word, "off", False) for word in ("false", "False", "0", "no")]
    + [(word, "queue", False) for word in ("true", "1", "yes", "on")],
)
def test_an_unknown_value_is_the_default_and_says_so(monkeypatch, caplog, value, mode, warns):
    """Like every other setting with a fixed list of values. A plain true or false is known."""
    monkeypatch.setenv("SHORT_REQUESTS_FIRST", value)
    assert importlib.reload(config_short_first).SHORT_REQUESTS_FIRST == mode
    assert ("is not one of queue, off; using queue" in caplog.text) is warns
    monkeypatch.undo()
    importlib.reload(config_short_first)


def test_a_detection_that_shares_an_answer_holds_nobody_up(line):
    """It waits for another detection and never takes a unit, but every film behind it waited too, beside idle units."""
    line.state.task_registry["shares an answer"] = {"status": "queued", "is_priority": False, "coalesced": True}
    line.state.task_arrival_order["shares an answer"] = 0
    line.add("film")
    assert not ordering.has_earlier_task(line.state, "film", False)
