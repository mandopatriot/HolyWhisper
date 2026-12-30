"""FW_EARLY_STOP_SEARCH: on by itself for large-v3-turbo on the processor, and what the log says about it."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

from modules.core import config_intel
from modules.inference.engines import engine_factory, faster_whisper_engine, fw_added_lines, fw_early_stop


@pytest.fixture(name="setting")
def _setting(monkeypatch):
    """Reads the settings again with FW_EARLY_STOP_SEARCH as given, None for unset, and once more at the end."""

    def read(value):
        monkeypatch.delenv("FW_EARLY_STOP_SEARCH", raising=False)
        if value is not None:
            monkeypatch.setenv("FW_EARLY_STOP_SEARCH", value)
        importlib.reload(config_intel)

    yield read
    monkeypatch.undo()
    importlib.reload(config_intel)


class _Library:
    """What the engine needs of faster-whisper's model. ``runs_on`` is where CTranslate2 put it, whatever was asked for."""

    runs_on = "cpu"

    def __init__(self, *_args, **_kwargs):
        self.model = SimpleNamespace(device=self.runs_on)

    def generate_with_fallback(self, *_args):
        """One answer."""

    def encode(self, features):
        """The encoder's output."""
        return features

    def add_word_timestamps(self, *_args, **_kwargs):
        """The words' times."""

    def transcribe(self, *_args, **_kwargs):
        """The lines, in whatever the library gives."""
        return "lines", "info"


def _engine(monkeypatch, model_id="large-v3-turbo", runs_on="cpu", asked="cpu", methods=None):
    kind = type("WhisperModel", (_Library,), {"runs_on": runs_on, **(methods or {})})
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=kind))
    monkeypatch.setattr(faster_whisper_engine, "_ensure_ct2_weights", str)
    return engine_factory.FasterWhisperEngine(str(model_id), device=asked)


def _searches(monkeypatch, **how):
    return fw_early_stop.searches(_engine(monkeypatch, **how).model)


@pytest.mark.parametrize(
    ("value", "turbo_on_the_processor", "elsewhere"),
    [(None, True, False), ("", True, False), ("maybe", True, False), ("true", True, True), ("false", False, False)],
)
def test_turbo_on_the_processor_decides_until_somebody_sets_it(setting, monkeypatch, value, turbo_on_the_processor, elsewhere):
    """Empty is what the Compose file hands on when it isn't set. A word nobody knows counts as unset too."""
    setting(value)
    assert _searches(monkeypatch) is turbo_on_the_processor
    assert _searches(monkeypatch, runs_on="cuda", asked="cuda") is elsewhere
    assert _searches(monkeypatch, model_id="large-v3") is elsewhere


def test_a_card_that_isnt_there_makes_it_the_processor(setting, monkeypatch):
    """It counts where the model runs, not where it was asked to."""
    setting(None)
    assert _searches(monkeypatch, runs_on="cpu", asked="cuda") is True


@pytest.mark.parametrize(
    ("model", "wanted"),
    [
        ("turbo", True),
        ("large-v3-turbo", True),
        ("deepdml/faster-whisper-large-v3-turbo-ct2", True),
        ("/app/model_cache/whisper-turbo", True),
        ("Systran/faster-whisper-large-v3", False),
        ("medium", False),
        ("/models/my-own", False),
        ("", False),
    ],
)
def test_turbo_is_known_by_its_name(setting, monkeypatch, model, wanted):
    """An alias, a repository or a folder. One that says nothing stays off."""
    setting(None)
    assert _searches(monkeypatch, model_id=model) is wanted


@pytest.mark.parametrize(
    ("folder", "config", "wanted"),
    [
        ("my-own", {"encoder_layers": 32, "decoder_layers": 4}, True),
        ("my-own", {"lang_ids": [1]}, False),
        ("my-turbo", {"lang_ids": [1]}, True),
        ("my-turbo", {"encoder_layers": 32, "decoder_layers": 32}, False),
    ],
)
def test_a_folders_config_counts_before_its_name(setting, monkeypatch, tmp_path, folder, config, wanted):
    """When it states the layers. A CTranslate2 conversion often doesn't, and then the name decides."""
    setting(None)
    (tmp_path / folder).mkdir()
    (tmp_path / folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert _searches(monkeypatch, model_id=tmp_path / folder) is wanted


@pytest.mark.parametrize(
    ("value", "how", "said"),
    [
        (None, {}, "is on: it isn't set to true or false, and this is large-v3-turbo on the processor."),
        (None, {"runs_on": "cuda"}, "is off: it isn't set to true or false, and by itself it's on only on the processor, not on cuda."),
        (None, {"model_id": "large-v3"}, "is off: it isn't set to true or false, and by itself it's on only for large-v3-turbo, which"),
        ("ture", {}, "is on: it isn't set to true or false, and"),
        ("true", {"runs_on": "cuda"}, "is on: it's set so."),
        ("false", {}, "is off: it's set so."),
        ("true", {"methods": {"encode": None}}, "is off: this faster-whisper lacks a method it needs."),
    ],
)
def test_the_log_says_it_once_for_each_model_and_why(setting, monkeypatch, caplog, value, how, said):
    """Nobody has to guess whether it runs."""
    setting(value)
    caplog.set_level("INFO")
    engine = _engine(monkeypatch, **how)
    engine.transcribe("/film.wav", language="en")
    told = [line for line in caplog.messages if "FW_EARLY_STOP_SEARCH is" in line]
    assert len(told) == 1 and said in told[0]


@pytest.mark.parametrize(("value", "led"), [("true", 1), ("false", 0)])
def test_the_lines_are_led_around_the_repair_only_when_its_on(setting, monkeypatch, value, led):
    """Off, the repair gets the library's answer itself, as before there was a search."""
    setting(value)
    engine = _engine(monkeypatch)
    with mock.patch.object(fw_added_lines, "around", side_effect=lambda repair, result: repair(result)) as around:
        with mock.patch.object(faster_whisper_engine.fw_flat_redecode, "wrap", side_effect=lambda *call: call[2]) as wrap:
            assert engine.transcribe("/film.wav", language="en") == ("lines", "info")
    assert around.call_count == led and wrap.call_args.args[2] == ("lines", "info")


def test_compose_leaves_the_choice_to_the_server():
    """docker-compose.yml passes an empty value on, which counts as unset."""
    compose = yaml.safe_load((Path(__file__).resolve().parents[3] / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "FW_EARLY_STOP_SEARCH=${FW_EARLY_STOP_SEARCH:-}" in compose["services"]["whisper-pro-asr"]["environment"]
