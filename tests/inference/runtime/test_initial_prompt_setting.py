"""INITIAL_PROMPT: the prompt for a request that brings none of its own, on both Whisper engines.

The setting used to reach no request: the pipeline always hands the engines an explicit
``initial_prompt``, and the only reader was a fallback for one left out.
"""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import config
from modules.inference.engines import engine_factory, intel_engine
from modules.inference.runtime import decode_options
from tests.config_reload_helpers import reloaded_config

REQUEST = {"language": "en", "task": "transcribe", "vad_filter": True, "word_timestamps": False}


def _options(own_prompt=None):
    """What the decode is told for a request with this prompt of its own."""
    return decode_options.for_decode({**REQUEST, "initial_prompt": own_prompt}, False)


@pytest.fixture(name="setting")
def _setting(monkeypatch):
    """INITIAL_PROMPT set on the server."""
    monkeypatch.setattr(config, "INITIAL_PROMPT", "Aoife, Siobhan.")


@pytest.mark.usefixtures("setting")
def test_a_request_without_a_prompt_gets_the_servers():
    """The decode carries it, and so do the gaps, which take their options from the decode."""
    assert _options()["initial_prompt"] == "Aoife, Siobhan."
    assert decode_options.for_gaps(_options())["initial_prompt"] == "Aoife, Siobhan."


@pytest.mark.usefixtures("setting")
def test_a_requests_own_prompt_replaces_the_servers():
    """The two are never joined."""
    assert _options("Names: Ada.")["initial_prompt"] == "Names: Ada."


@pytest.mark.usefixtures("restore_config_after_reload")
@pytest.mark.parametrize(("env", "expected"), [({}, None), ({"INITIAL_PROMPT": "  "}, None), ({"INITIAL_PROMPT": " Aoife. "}, "Aoife.")])
def test_unset_or_blank_means_no_prompt(monkeypatch, env, expected):
    """The default is empty, so a server without the setting decodes as it always did."""
    monkeypatch.delenv("INITIAL_PROMPT", raising=False)
    with reloaded_config(env):
        assert _options()["initial_prompt"] == expected


@pytest.mark.usefixtures("setting")
def test_intel_whisper_decodes_with_it():
    """The generation config the OpenVINO pipeline is called with holds the prompt."""
    with mock.patch("importlib.import_module", return_value=mock.MagicMock()):
        engine = intel_engine.IntelWhisperEngine("path", "CPU")
        engine.pipeline.get_generation_config.return_value = SimpleNamespace(initial_prompt=None, lang_to_id={}, task_to_id={})
        options = _options()
        gen_config = engine.prepare_gen_config(options.pop("language"), options.pop("task"), **options)
    assert gen_config.initial_prompt == "Aoife, Siobhan."


@pytest.mark.usefixtures("setting")
def test_faster_whisper_decodes_with_it():
    """faster-whisper's transcribe is called with the prompt."""
    library = mock.MagicMock()
    model = library.WhisperModel.return_value
    model.transcribe.return_value = (iter(()), mock.MagicMock())
    with mock.patch("importlib.import_module", return_value=library):
        engine = engine_factory.FasterWhisperEngine(
            model_id="test-model", device="cpu", device_index=0, compute_type="int8", cpu_threads=4, download_root="/tmp"
        )
        engine.transcribe("dummy.wav", **_options())
    assert model.transcribe.call_args.kwargs["initial_prompt"] == "Aoife, Siobhan."
