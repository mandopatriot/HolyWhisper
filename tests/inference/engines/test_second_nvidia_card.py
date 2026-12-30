"""Two NVIDIA cards (MAX_CUDA_UNITS=2): each one's jobs run on it, in a worker process of its own.

No card takes part. The tests look at what the workers and CTranslate2 are told.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.inference.engines import engine_factory, isolated_engine
from modules.inference.pipeline.preprocessing import isolated

_FIRST, _SECOND = ({"type": "CUDA", "id": f"cuda:{card}", "name": f"NVIDIA GPU {card}"} for card in (0, 1))


class _Worker:
    """Stands in for a WorkerChannel and keeps what it was asked to load."""

    def __init__(self, _worker_main, **_options):
        self.loaded: list[dict] = []

    def call(self, cmd, **args):
        """Answer a request. Loading gives back the handle, as the workers do."""
        if cmd in ("load", "load_model"):
            self.loaded.append(args)
            return args["unit"]["id"]
        return {"loaded": True, "providers": []} if cmd == "state" else "cuda"

    def call_with_generation(self, cmd, **args):
        """The same with the worker's generation."""
        return self.call(cmd, **args), 0

    def stream(self, _cmd, **args):
        """A separation that ends at once."""
        yield {"event": "result", "path": args["audio_path"]}


@pytest.fixture(name="start", params=["FASTER-WHISPER", "PARAKEET", "vocal isolation"])
def _start(request, monkeypatch):
    """Start the engine or the isolation on some units, and give back each worker's loads."""
    for module, name in ((isolated_engine.worker_channel, "WorkerChannel"), (isolated, "_Channel")):
        monkeypatch.setattr(module, name, _Worker)
    for module in (isolated_engine, isolated):
        monkeypatch.setattr(module, "_CHANNELS", {})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def start(*units):
        for unit in units:
            if request.param == "vocal isolation":
                isolated.IsolatedPreprocessor(unit).preprocess_audio("/audio.wav")
            else:
                isolated_engine.IsolatedEngine(request.param, "model", unit)
        return [worker.loaded for worker in (*getattr(isolated_engine, "_CHANNELS").values(), *getattr(isolated, "_CHANNELS").values())]

    return start


@pytest.mark.parametrize(("unit", "card"), [(_FIRST, 0), (_SECOND, 1)])
def test_the_model_is_loaded_on_the_unit_s_own_card(unit, card):
    """CTranslate2 gets the card's number. Without one it takes the first card."""
    faster_whisper = SimpleNamespace(WhisperModel=mock.MagicMock())
    with mock.patch.dict("sys.modules", faster_whisper=faster_whisper):
        engine_factory.create_engine("FASTER-WHISPER", "some/model", unit)
    assert faster_whisper.WhisperModel.call_args.kwargs["device_index"] == card


def test_the_second_card_has_a_worker_that_sees_only_that_card(start):
    """So two jobs run at the same time, and what always takes the first card (audio-separator) takes the right one."""
    first, second = start(_FIRST, _SECOND)
    assert [load["unit"] for load in first] == [_FIRST]
    assert "CUDA_VISIBLE_DEVICES" not in first[0]["env"]
    assert [load["unit"] for load in second] == [_SECOND | {"id": "cuda:0"}]
    assert second[0]["env"]["CUDA_VISIBLE_DEVICES"] == "1"


@pytest.mark.parametrize(("visible", "card"), [("2,5", "5"), ("GPU-aaaa, GPU-bbbb", "GPU-bbbb")])
def test_cards_chosen_for_the_container_stay_chosen(start, monkeypatch, visible, card):
    """CUDA_VISIBLE_DEVICES may name some of the host's cards. The unit's number counts among those."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    _, second = start(_FIRST, _SECOND)
    assert second[0]["env"]["CUDA_VISIBLE_DEVICES"] == card


def test_two_intel_gpus_still_share_one_worker(start):
    """Only NVIDIA cards get one each. An Intel worker tells its GPUs apart by their ids."""
    units = [{"type": "GPU", "id": f"GPU.{card}", "name": f"Intel GPU {card}"} for card in (0, 1)]
    (loads,) = start(*units)
    assert [load["unit"] for load in loads] == units
