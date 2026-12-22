"""Which model serves a call on a NeMo engine (modules/inference/engines/nemo_routing.py)."""

import pytest

from modules.core import nemo_catalog
from modules.inference.engines import nemo_routing

PARAKEET = nemo_catalog.CATALOG["nemo-parakeet-tdt-0.6b-v3"]
PARAKEET_EN = nemo_catalog.CATALOG["nemo-parakeet-tdt-0.6b-v2"]


@pytest.mark.parametrize(
    ("spec", "language", "task", "target"),
    [
        # Covered languages are transcribed by the NeMo model, in their own language.
        (PARAKEET, "de", "transcribe", "nemo"),
        (PARAKEET, "fr", "transcribe", "nemo"),
        # Outside the 25 -- the model would transcribe Japanese into the nearest European
        # language it knows, so Whisper must take it.
        (PARAKEET, "ja", "transcribe", "whisper"),
        (PARAKEET, "zh", "translate", "whisper"),
        # The English-only Parakeet covers English and nothing else.
        (PARAKEET_EN, "en", "transcribe", "nemo"),
        (PARAKEET_EN, "de", "transcribe", "whisper"),
        # Translation: Parakeet has none, so Whisper translates.
        (PARAKEET, "de", "translate", "whisper"),
        (PARAKEET, "uk", "translate", "whisper"),
        # Translating English is transcribing it, whichever Parakeet.
        (PARAKEET, "en", "translate", "nemo"),
        (PARAKEET_EN, "en", "TRANSLATE", "nemo"),
    ],
)
def test_route_table(spec, language, task, target):
    """Every row of the routing table in nemo_routing's docstring."""
    route = nemo_routing.choose(spec, language, task)
    assert route.target == target
    assert route.reason


@pytest.mark.parametrize("language", [None, "", "  "])
def test_no_language_goes_to_whisper_because_only_it_can_identify_one(language):
    """Detection failed upstream, or this is the pipeline's own detection fallback."""
    route = nemo_routing.choose(PARAKEET, language, "transcribe")
    assert route.target == nemo_routing.TARGET_WHISPER
    assert route.language is None


@pytest.mark.parametrize(("tag", "code"), [("pt-BR", "pt"), ("de_AT", "de"), (" EN ", "en")])
def test_regional_tags_collapse_to_their_language(tag, code):
    """pt-BR is Portuguese for routing purposes."""
    route = nemo_routing.choose(PARAKEET, tag, "transcribe")
    assert route.target == nemo_routing.TARGET_NEMO
    assert route.language == code


def test_a_routed_language_is_kept_for_the_log_and_the_answer():
    """The route keeps the language it was decided by."""
    assert nemo_routing.choose(PARAKEET, "de", "translate").language == "de"
    assert nemo_routing.choose(PARAKEET, "en", "translate").language == "en"
