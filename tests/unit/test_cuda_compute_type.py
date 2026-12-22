"""ASR_COMPUTE_TYPE=AUTO on an NVIDIA card: float16 wherever CTranslate2 has it, and a type that loads elsewhere.

No GTX 10 card was tested. The sets are what CTranslate2's source gives for each generation.
"""

from unittest import mock

import pytest

from modules.core import logging_setup
from tests.config_reload_helpers import reloaded_config, restore_config_after_reload

RTX = {"float32", "float16", "int8", "int8_float16", "int8_float32", "bfloat16", "int8_bfloat16"}
VOLTA = {"float32", "float16", "int8", "int8_float16", "int8_float32"}
GTX_10 = {"float32", "int8", "int8_float32"}
OLDER = {"float32"}

_ = restore_config_after_reload
pytestmark = pytest.mark.usefixtures("restore_config_after_reload")


def _resolved(cards, **env):
    """``(COMPUTE_TYPE, where it came from, cards asked)`` on a host with these cards, each given as its supported types."""
    env = {"ASR_DEVICE": "AUTO", "ASR_COMPUTE_TYPE": "AUTO", "MAX_CUDA_UNITS": str(len(cards)), **env}
    with (
        mock.patch("ctranslate2.get_supported_compute_types", side_effect=lambda _device, index=0: cards[index]) as asked,
        reloaded_config(env, cuda_count=len(cards)) as config,
    ):
        return config.COMPUTE_TYPE, config.COMPUTE_TYPE_SOURCE, asked.call_count


@pytest.mark.parametrize("device", ["AUTO", "CUDA"])
@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        ([RTX], "float16"),
        ([VOLTA], "float16"),
        ([GTX_10], "int8_float32"),
        ([OLDER], "float32"),
        ([RTX, RTX], "float16"),
        ([RTX, GTX_10], "int8_float32"),
    ],
)
def test_auto_picks_what_every_card_supports(cards, expected, device):
    """float16 was fixed for any NVIDIA card, and CTranslate2 refuses it on a GTX 10: every load failed."""
    compute, source, _asked = _resolved(cards, ASR_DEVICE=device)
    assert compute == expected
    assert source == f"AUTO (the card supports {', '.join(sorted(set.intersection(*cards)))})"


def test_a_type_the_user_set_is_kept():
    """Also one the card doesn't have: CTranslate2 says so when it loads."""
    assert _resolved([GTX_10], ASR_COMPUTE_TYPE="float16") == ("float16", "ASR_COMPUTE_TYPE", 0)


def test_a_card_that_transcribes_nothing_is_not_asked():
    """ASR on the CPU of a host with a card stays int8."""
    assert _resolved([RTX], ASR_DEVICE="CPU") == ("int8", "AUTO", 0)


def test_without_an_answer_it_stays_float16():
    """A CTranslate2 that can't say keeps what every card got before."""
    with (
        mock.patch("ctranslate2.get_supported_compute_types", side_effect=RuntimeError("no driver")),
        reloaded_config({"ASR_DEVICE": "AUTO", "ASR_COMPUTE_TYPE": "AUTO"}, cuda_count=1) as config,
    ):
        assert config.COMPUTE_TYPE == "float16"
        assert "no driver" in config.COMPUTE_TYPE_SOURCE


@pytest.mark.parametrize(("device", "shown"), [("cuda", 1), ("cpu", 0)])
def test_the_startup_banner_says_why(device, shown, caplog):
    """One line under the ASR Runtime, on a host that transcribes on an NVIDIA card."""
    with (
        mock.patch("modules.core.config.ASR_ENGINE_DEVICE", device),
        mock.patch("modules.core.config.COMPUTE_TYPE_SOURCE", "AUTO (the card supports float32, int8)"),
        caplog.at_level("INFO"),
    ):
        logging_setup.log_banner()
    assert caplog.text.count("Compute Type Source           : AUTO (the card supports float32, int8)") == shown
