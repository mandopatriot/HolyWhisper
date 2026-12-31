"""An image without cuBLAS doesn't take an NVIDIA card: every request on it would fail."""

import logging
from unittest import mock

import pytest

from modules.core import config_helpers
from modules.core.cuda_libraries import missing
from modules.core.process_exec import CommandExecutionError, CommandResult, CommandTimeoutError
from tests.config_reload_helpers import reloaded_config

_NOT_THERE = "{}: cannot open shared object file: No such file or directory"


@pytest.fixture(name="look")
def fixture_look(monkeypatch, caplog):
    """Look in an image where opening a library ends so: nothing is wrong, or the loader's words with the library's name put in."""

    def look(*ends, device=""):
        monkeypatch.setenv("ASR_DEVICE", device)
        names = ("libcublas.so.12", "libcublas.so.13")
        said = [CommandResult(0, f"{end.format(name)}\n" if end else "", "") for name, end in zip(names, ends)]
        with mock.patch("modules.core.process_exec.run_capture", side_effect=said) as opened, caplog.at_level(logging.WARNING):
            answer = missing()
        asked = names[: 1 if ends[0] is None else 2]
        assert [call.args[0][-1] for call in opened.call_args_list] == list(asked), "the second one only without the first"
        return answer, [(record.levelname, record.getMessage()) for record in caplog.records]

    return look


@pytest.mark.parametrize("ends", [(None, None), (None, _NOT_THERE), (_NOT_THERE, None)])
def test_one_of_the_libraries_is_enough(look, ends):
    """CTranslate2 opens the one it was built with, and nothing is said."""
    assert look(*ends) == (False, [])


def test_without_them_the_card_stays_out(look):
    """The log names an image that can use the card."""
    answer, [(level, line)] = look(_NOT_THERE, _NOT_THERE)
    assert answer
    assert level == "WARNING"
    assert "nvidia, nvidia-intel or latest" in line


@pytest.mark.parametrize("device", ["CUDA", "cuda:1", " nvidia"])
def test_an_owner_who_names_the_card_is_told_so(look, device):
    """The work goes elsewhere against the owner's word, so it's an error with that word in it and what to do."""
    answer, [(level, line)] = look(_NOT_THERE, _NOT_THERE, device=device)
    assert answer
    assert level == "ERROR"
    assert f"ASR_DEVICE={device.strip()} counts as unset" in line
    assert "remove ASR_DEVICE" in line


@pytest.mark.parametrize("other", ["libcublasLt.so.12: cannot open shared object file: No such file or directory", "{}: file too short"])
def test_any_other_fault_keeps_the_card(look, other):
    """A look that fails for another reason switches nobody's card off."""
    answer, [(level, line)] = look(other, _NOT_THERE)
    assert not answer
    assert level == "WARNING"
    assert "used all the same" in line


@pytest.mark.parametrize("fault", [OSError("no memory"), CommandTimeoutError("too long"), CommandExecutionError(["python3"], -11, "")])
def test_a_look_that_breaks_off_keeps_the_card(fault, caplog):
    """The other process couldn't start, hung or crashed. That says nothing about the card."""
    with mock.patch("modules.core.process_exec.run_capture", side_effect=fault):
        assert not missing()
    assert "the look itself failed" in caplog.text


def test_the_library_is_opened_in_another_process(monkeypatch, caplog):
    """The real look, with nothing made up: the loader's own words come back from there."""
    monkeypatch.setattr("modules.core.cuda_libraries._NAMES", ("libc.so.6",))
    assert not missing()
    monkeypatch.setattr("modules.core.cuda_libraries._NAMES", ("libnobody.so.1",))
    assert missing()
    assert "no libnobody.so.1" in caplog.text


@pytest.mark.parametrize(("libraries", "allowed", "units"), [(True, 1, ["cuda:0"]), (True, 0, []), (False, 1, []), (False, 0, [])])
def test_the_pool_has_only_a_card_that_works(libraries, allowed, units):
    """With MAX_CUDA_UNITS=0 nobody looks, so nothing is said about a card that was taken out on purpose."""
    beginning = {"device": "CPU", "prep_device": "CPU", "compute": "int8"}
    found, state = [], dict(beginning)
    with (
        mock.patch("ctranslate2.get_cuda_device_count", return_value=2),
        mock.patch("modules.core.cuda_libraries.missing", return_value=not libraries) as looked,
    ):
        getattr(config_helpers, "_detect_cuda_hardware")(allowed, found, state)
    assert [unit["id"] for unit in found] == units
    assert looked.called == bool(allowed)
    assert state == ({"device": "CUDA", "prep_device": "CUDA", "compute": "float16"} if units else beginning)


@pytest.mark.usefixtures("restore_config_after_reload")
@pytest.mark.parametrize("device", ["AUTO", "CUDA", "cuda:0", "NVIDIA"])
def test_a_card_left_out_counts_nowhere(device):
    """Named or not: device, precision and isolation are the processor's, or it would get the card's bigger default model too."""
    isolation = device.replace("NVIDIA", "AUTO")  # only ASR_DEVICE takes any other word as AUTO
    env = {"ASR_ENGINE": "", "ASR_DEVICE": device, "ASR_PREPROCESS_DEVICE": isolation, "ASR_ISOLATE_PREPROCESSING": "0"}
    with mock.patch("modules.core.cuda_libraries.missing", return_value=True), reloaded_config(env, cuda_count=1) as config:
        assert [unit["id"] for unit in config.HARDWARE_UNITS] == ["CPU"]
        assert (config.DEVICE, config.PREPROCESS_DEVICE, config.COMPUTE_TYPE) == ("CPU", "CPU", "int8")
    with reloaded_config(env, cuda_count=1) as config:
        assert (config.DEVICE, config.COMPUTE_TYPE) == ("CUDA", "float16"), "nothing is left of it"
        assert config.PREPROCESS_DEVICE.startswith("CUDA")
