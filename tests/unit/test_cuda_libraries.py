"""An image without cuBLAS doesn't take an NVIDIA card: every request on it would fail."""

import logging
from unittest import mock

import pytest

from modules.core import config_helpers
from modules.core.cuda_libraries import missing

_NOT_THERE = "{}: cannot open shared object file: No such file or directory"


@pytest.fixture(name="look")
def fixture_look(monkeypatch, caplog):
    """Look in an image where opening a library ends so: nothing is wrong, or the loader's words with the library's name put in."""

    def look(*ends, device=""):
        monkeypatch.setenv("ASR_DEVICE", device)
        names = ("libcublas.so.12", "libcublas.so.13")
        problems = [end and OSError(end.format(name)) for name, end in zip(names, ends)]
        with mock.patch("ctypes.CDLL", side_effect=problems) as opened, caplog.at_level(logging.WARNING):
            answer = missing()
        assert [call.args for call in opened.call_args_list] == [(name,) for name in names]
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
    """The work goes to the processor against the owner's word, so it's an error with that word in it."""
    answer, [(level, line)] = look(_NOT_THERE, _NOT_THERE, device=device)
    assert answer
    assert level == "ERROR"
    assert f"ASR_DEVICE={device.strip()} doesn't work here" in line


@pytest.mark.parametrize("other", ["libcublasLt.so.12: cannot open shared object file: No such file or directory", "{}: file too short"])
def test_any_other_fault_keeps_the_card(look, other):
    """A look that fails for another reason switches nobody's card off."""
    answer, [(level, line)] = look(other, _NOT_THERE)
    assert not answer
    assert level == "WARNING"
    assert "used all the same" in line


@pytest.mark.parametrize(("libraries", "allowed", "units"), [(True, 1, ["cuda:0"]), (True, 0, []), (False, 1, []), (False, 0, [])])
def test_the_pool_has_only_a_card_that_works(libraries, allowed, units):
    """With MAX_CUDA_UNITS=0 nobody looks, so nothing is said about a card that was taken out on purpose."""
    found, state = [], {"device": "CPU", "prep_device": "CPU", "compute": "int8"}
    with (
        mock.patch("ctranslate2.get_cuda_device_count", return_value=2),
        mock.patch("modules.core.cuda_libraries.missing", return_value=not libraries) as looked,
    ):
        getattr(config_helpers, "_detect_cuda_hardware")(allowed, found, state)
    assert [unit["id"] for unit in found] == units
    assert looked.called == bool(allowed)
    assert state["device"] == ("CUDA" if units else "CPU")
