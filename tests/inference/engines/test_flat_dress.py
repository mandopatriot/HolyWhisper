"""flat_dress: the first decode's words in the second decode's look."""

import pytest

from modules.inference.engines import flat_dress


@pytest.mark.parametrize(
    ("old", "new", "dressed"),
    [
        (["every old boat", "needs paint"], "Every old boat? Needs paint!", ["Every old boat?", "Needs paint!"]),
        (["pantry", "and them", "bring it over"], "Henry. And them? Bring it over.", ["pantry.", "And them?", "Bring it over."]),
        (["the painted shed", "later"], "The shed.", ["The painted shed.", "Later"]),
        (["who was it", "neighbour"], "Who was it, um, Neighbour?", ["Who was it,", "Neighbour?"]),
        (["yes", "sir"], "Yes. Well, sir.", ["Yes.", "Sir."]),
        (["wait", "what"], "Wait... what?", ["Wait...", "what?"]),
        (["uh-oh its late"], "Uh, oh! It's late.", ["Uh-oh! It's late."]),
        (["qué pasa"], "¿Qué pasa?", ["¿Qué pasa?"]),
        (["nothing alike"], "Other words here.", ["nothing alike"]),
        (["at 5 pm it began", "we left"], "At 5 p.m. it began. We left.", ["At 5 pm it began.", "We left."]),
        (["it was plan", "we left"], "It was plan B. We left.", ["It was plan.", "We left."]),
        (["then I saw Robin", "leave"], "Then i saw robin leave.", ["Then I saw Robin", "leave."]),
    ],
    ids=[
        "plain",
        "misheard",
        "dropped",
        "added",
        "added-after-a-stop",
        "goes-on",
        "hyphen-and-apostrophe",
        "spanish",
        "no-word-shared",
        "p.m.",
        "one-letter",
        "capitals-stay",
    ],
)
def test_words_stay_and_take_the_new_look(old, new, dressed):
    """A misheard, dropped or added word of the second decode changes no word of the first."""
    assert flat_dress.dress(old, new) == dressed


def test_no_word_comes_or_goes_and_spaces_stay():
    """Word pieces with their leading space: the same letters come out, in the same pieces."""
    old = [" every", " old", " boat", " needs", " paint"]
    out = flat_dress.dress(old, "Every old boot, needs a pint.")
    assert out == [" Every", " old", " boat,", " needs", " paint"]


def test_marks_that_are_there_stay():
    """A sentence that has its marks keeps them."""
    assert flat_dress.dress(["Always.", "is um"], "Always, um, god.") == ["Always.", "Is um,"]


def test_a_line_that_is_there_twice_takes_the_look_at_its_last_place():
    """The decoder's words can hold an abandoned try before the one that counts."""
    assert flat_dress.dress(["we", "leave", "we", "leave"], "We leave.")[2:] == ["We", "leave."]


def test_shared_counts_words_in_the_same_order():
    """Each word for itself, without capitals, marks and apostrophes; nothing shared with an empty text."""
    assert flat_dress.shared("no no no", "No, no.") == pytest.approx(2 / 3)
    assert flat_dress.shared("its late", "Late. It's") == 0.5
    assert flat_dress.shared("", "Yes.") == 0.0


def test_words_written_as_in_their_own_text_get_no_capital_the_text_does_not_have():
    """An abbreviation's full stop ends no sentence. The text knows that already, the words only copy it."""
    text = '"What?" he said at 5 p.m. on the U.S. side. Then it was over.'
    old = [" " + word.lower() for word in text.split()]
    assert "".join(flat_dress.copied(old, text)).strip() == text
