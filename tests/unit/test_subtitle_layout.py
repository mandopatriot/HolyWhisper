"""Default subtitle layout (modules/core/subtitle_layout.py) and its use by the SRT/VTT writers."""

import importlib
import random
from unittest import mock

import pytest

from modules.core import config_subtitles, subtitle_breaks, subtitle_layout, subtitles

_LONG = (
    "Was that climbing like a mountain or was that swinging like a ladder I'm thinking "
    "and I want to know which one of those it was before the rain starts again"
)


_RULES = {"pauses", "hold", "fragments", "phrases"}


def _cues(segments, width=42, lines=2):
    return subtitle_layout.lay_out(segments, max_line_width=width, max_lines=lines)


def _blocks(srt):
    return [block.split("\n") for block in srt.strip().split("\n\n")]


def _lines(cue):
    return cue["text"].split("\n")


@pytest.fixture(autouse=True)
def _defaults():
    with mock.patch.multiple(
        "modules.core.config_subtitles",
        SUBTITLE_DEFAULT_LAYOUT=True,
        SUBTITLE_MAX_LINE_WIDTH=42,
        SUBTITLE_MAX_LINES=2,
        SUBTITLE_MIN_DURATION=1.0,
        SUBTITLE_MAX_CPS=20.0,
        SUBTITLE_MAX_DURATION=5.0,
        SUBTITLE_MIN_GAP=0.084,
        SUBTITLE_READABILITY=frozenset(),  # each rule has its own tests
    ):
        yield


@pytest.fixture(name="rule")
def _rule(monkeypatch):
    """Switches one rule of ``SUBTITLE_READABILITY`` on, and no other."""
    return lambda name: monkeypatch.setattr(config_subtitles, "SUBTITLE_READABILITY", frozenset({name}))


class TestCues:
    """Splitting a segment into cues: fit, balance, break quality, timing."""

    def test_short_segment_is_one_cue_with_its_fields(self):
        """A segment that fits keeps its fields, words included."""
        cues = _cues([{"start": 1.0, "end": 3.0, "text": "Hello there.", "sung": False, "words": [{"word": "Hello"}]}])
        assert cues == [{"start": 1.0, "end": 3.0, "text": "Hello there.", "sung": False, "words": [{"word": "Hello"}]}]

    def test_long_segment_splits_into_cues_that_fit_and_keeps_every_word(self):
        """Every cue fits 2 x 42, and no word is lost or reordered."""
        cues = _cues([{"start": 10.0, "end": 20.0, "text": _LONG}])
        assert len(cues) > 1
        assert " ".join(" ".join(_lines(cue)) for cue in cues) == _LONG
        for cue in cues:
            assert len(_lines(cue)) <= 2
            assert all(len(line) <= 42 for line in _lines(cue))
        assert cues[0]["start"] == 10.0

    def test_cue_break_prefers_a_sentence_end(self):
        """Two sentences that need two cues are split between them."""
        text = "I told you I had a list for moving the piano by the sea. The people of Paris will answer to it quickly"
        cues = _cues([{"start": 0.0, "end": 9.0, "text": text}])
        assert " ".join(_lines(cues[0])) == "I told you I had a list for moving the piano by the sea."

    def test_cue_never_ends_on_an_article(self):
        """A break right after "the" or "a" is avoided when another fits."""
        cues = _cues([{"start": 0.0, "end": 9.0, "text": _LONG}])
        for cue in cues[:-1]:
            assert cue["text"].split()[-1].lower() not in {"a", "the", "an"}

    def test_an_abbreviation_is_not_a_sentence_end(self):
        """An abbreviation like "U.S." does not attract a break the way a full stop does."""
        cue = _cues([{"start": 0.0, "end": 3.0, "text": "There are letters inside the U.S. government."}])[0]
        assert _lines(cue)[0].split()[-1] != "U.S."

    def test_of_does_not_start_a_cue(self):
        """ "of" binds to the noun before it, so a cue break avoids "... choir | of yours"."""
        text = "One of the six musicians of that little village choir of yours is boarding a flight today."
        cues = _cues([{"start": 0.0, "end": 7.0, "text": text}])
        assert all(not cue["text"].startswith("of ") for cue in cues[1:])

    def test_split_times_follow_the_words_when_they_spell_the_text(self):
        """Word timings time each part; the first cue starts at its first word, inside the segment."""
        tokens = _LONG.split()
        words = [{"word": f" {token}", "start": 10.0 + i * 0.3, "end": 10.25 + i * 0.3} for i, token in enumerate(tokens)]
        cues = _cues([{"start": 9.9, "end": 30.0, "text": _LONG, "words": words}])
        second_first = len(" ".join(_lines(cues[0])).split())
        assert cues[1]["start"] == pytest.approx(10.0 + second_first * 0.3)
        assert cues[0]["start"] == pytest.approx(10.0)
        assert all("words" not in cue for cue in cues), "split cues drop the words they no longer match"

    @pytest.mark.parametrize("pieces", [(" so", "-called"), (" 50", "%"), (" 10", ":30"), (" nice",)])
    def test_a_token_in_several_words_keeps_the_word_times(self, pieces):
        """Whisper splits "so-called", "50%" and "10:30"; the line after a long silence still starts when it is spoken."""
        words = [{"word": " Wait", "start": 10.15, "end": 10.5}, {"word": " here.", "start": 10.5, "end": 10.9}]
        words += [{"word": piece, "start": 32.15 + i * 0.2, "end": 32.35 + i * 0.2} for i, piece in enumerate(pieces)]
        words.append({"word": " surprise.", "start": 32.8, "end": 33.47})
        cues = _cues([{"start": 10.15, "end": 33.47, "text": f"Wait here.{''.join(pieces)} surprise.", "words": words}])
        assert [cue["start"] for cue in cues] == [pytest.approx(10.15), pytest.approx(32.15)]

    @pytest.mark.parametrize("spelled", [(" so", "-called", " more"), (" so",), (" so", " what"), ()])
    def test_words_that_spell_something_else_are_not_used(self, spelled):
        """Words that spell more, less or something else than the text leave the segment's own times."""
        words = [{"word": word, "start": 12.0 + i, "end": 12.5 + i} for i, word in enumerate(spelled)]
        assert _cues([{"start": 10.0, "end": 14.0, "text": "so-called", "words": words}])[0]["start"] == pytest.approx(10.0)

    def test_a_one_cue_segment_starts_at_its_first_word_and_keeps_its_end(self):
        """A segment that starts on noise before the speech (5 s before it, on film D) shows its text when it is spoken."""
        words = [{"word": " Wee,", "start": 666.14, "end": 666.5}, {"word": " finish.", "start": 667.0, "end": 667.6}]
        cues = _cues([{"start": 661.33, "end": 668.91, "text": "Wee, finish.", "words": words}])
        assert (cues[0]["start"], cues[0]["end"]) == (pytest.approx(666.14), pytest.approx(668.91))

    def test_word_times_never_move_a_cue_outside_its_segment(self):
        """Words placed before a corrected segment start are held to the segment; the end is the segment's."""
        words = [{"word": " Okay", "start": 9.5, "end": 10.2}, {"word": " then.", "start": 10.4, "end": 12.5}]
        cues = _cues([{"start": 10.0, "end": 12.0, "text": "Okay then.", "words": words}])
        assert (cues[0]["start"], cues[0]["end"]) == (pytest.approx(10.0), pytest.approx(12.0))

    def test_words_after_the_segment_never_push_a_split_cue_past_it(self):
        """Matched words that all lie past the segment end are held to it (cubic, PR #51)."""
        tokens = _LONG.split()
        words = [{"word": f" {token}", "start": 40.0 + i * 0.3, "end": 40.25 + i * 0.3} for i, token in enumerate(tokens)]
        cues = _cues([{"start": 9.9, "end": 30.0, "text": _LONG, "words": words}])
        assert all(cue["start"] <= 30.0 for cue in cues)

    def test_without_words_a_one_cue_segment_keeps_its_times(self):
        """No words: the decoder segment's start stands, as before."""
        cues = _cues([{"start": 661.33, "end": 668.91, "text": "Wee, finish."}])
        assert cues[0]["start"] == pytest.approx(661.33)

    def test_word_timed_speech_over_five_seconds_is_split(self):
        """A short text spoken over more than 5 s becomes cues of at most 5 s of speech."""
        text = "Well I suppose we could try that one more time"
        words = [{"word": token, "start": i * 1.0, "end": i * 1.0 + 0.8} for i, token in enumerate(text.split())]
        cues = _cues([{"start": 0.0, "end": 9.8, "text": text, "words": words}])
        assert len(cues) == 2
        assert all(cue["end"] - cue["start"] <= 5.0 for cue in cues)

    def test_split_times_share_characters_when_words_do_not_match(self):
        """Without matching words, each cue gets its share of the characters."""
        cues = _cues([{"start": 0.0, "end": 10.0, "text": _LONG, "words": [{"word": "x", "start": 0, "end": 1}]}])
        first_text = " ".join(_lines(cues[0]))
        assert cues[1]["start"] == pytest.approx(10.0 * (len(first_text) + 1) / (len(_LONG) + 1), abs=0.01)

    def test_word_longer_than_a_line_gets_its_own_line(self):
        """Greedy wrap never drops a word longer than the line."""
        assert subtitle_layout.wrap_lines(["a", "x" * 50, "b"], 42) == ["a", "x" * 50, "b"]


class TestReview:
    """Edge cases raised in review."""

    def test_no_is_a_sentence_end(self):
        """A sentence-final "No." is a real sentence end, with no weak-ending penalty."""
        assert subtitle_breaks.kind("No.", "Wait") == "sentence"
        assert subtitle_breaks.cost(["No.", "Wait"], 0) == 0.0

    def test_an_over_width_word_counts_as_one_line(self):
        """A cue holding a word longer than a line is still a candidate when it fits."""
        tokens = ["x" * 50, "y" * 40]
        context = subtitle_layout._ChunkContext(tokens, None, 42, 2, 91)
        assert not context.too_long(0, 1)

    @pytest.mark.parametrize("long", ["きゃ" + "ぁ" * 20, "a" * 50, "…" * 50])
    def test_the_bound_leaves_out_no_cue_that_fits(self, long):
        """The same cues as a search that tries every start, with words longer than a line anywhere."""
        for seed in range(25):
            rng = random.Random(seed)
            words = rng.choices(["the", "a", "walked", "hotel,", "never.", "because"], k=30) + [long] * rng.randint(1, 3)
            rng.shuffle(words)
            segment = {"start": 0.0, "end": 12.0, "text": " ".join(words)}
            bounded = _cues([dict(segment)])
            with mock.patch.object(subtitle_layout._ChunkContext, "too_long", return_value=False):
                assert bounded == _cues([dict(segment)])

    def test_a_word_longer_than_a_line_doesnt_make_the_search_long(self):
        """Each end tries at most a cue's worth of starts. Without a bound it was over 7,000 tries here."""
        text = "word " * 60 + "a" * 50 + " word" * 60
        with mock.patch.object(subtitle_layout, "_fits", wraps=subtitle_layout._fits) as fits:
            _cues([{"start": 0.0, "end": 60.0, "text": text}])
        assert fits.call_count < 121 * 20

    def test_two_full_lines_are_a_candidate(self):
        """A cue of two full 42-character lines (85 characters joined) is not pruned."""
        line = "x" * 20 + " " + "y" * 21
        context = subtitle_layout._ChunkContext((line + " " + line).split(), None, 42, 2, 85)
        assert not context.too_long(0, 3)

    def test_the_gap_wins_over_the_minimum_length(self):
        """A cue squeezed by the next keeps the gap, even if that leaves it under 0.1 s."""
        segments = [
            {"start": 0.0, "end": 0.5, "text": "A long first line that will not merge with the next one"},
            {"start": 0.15, "end": 2.0, "text": "Next."},
        ]
        cues = _cues(segments)
        assert cues[0]["end"] == pytest.approx(0.15 - 0.084)

    def test_long_segment_search_stays_bounded(self):
        """A 400-word segment is laid out quickly: the search only tries a cue's worth of starts."""
        text = " ".join(["word"] * 400)
        cues = _cues([{"start": 0.0, "end": 200.0, "text": text}])
        assert sum(len(cue["text"].split()) for cue in cues) == 400


class TestLines:
    """Breaking a cue into lines."""

    def test_text_that_fits_one_line_stays_one_line(self):
        """Forty-two characters or fewer is a single line."""
        cue = _cues([{"start": 0.0, "end": 3.0, "text": "This line is exactly forty-two characters"}])[0]
        assert "\n" not in cue["text"]

    def test_two_lines_are_balanced(self):
        """The two lines of a cue differ by little, not filled top-first."""
        text = "Was that climbing like a mountain or was that swinging like a ladder"
        top, bottom = _lines(_cues([{"start": 0.0, "end": 4.0, "text": text}])[0])
        assert abs(len(top) - len(bottom)) <= 10
        assert max(len(top), len(bottom)) <= 42

    def test_line_break_prefers_a_comma(self):
        """A clause end near the middle wins over the exact middle."""
        text = "If you want to win this game, you are going to need a good coach"
        assert _lines(_cues([{"start": 0.0, "end": 4.0, "text": text}])[0])[0] == "If you want to win this game,"

    def test_writer_keeps_the_layout_line_breaks(self):
        """The SRT writer does not re-wrap the balanced lines greedily."""
        text = "Was that climbing like a mountain or was that swinging like a ladder"
        with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
            srt = subtitles.generate_srt({"segments": [{"start": 0.0, "end": 4.0, "text": text}]}, default_layout=True)
        assert _blocks(srt)[0][2:] == _lines(_cues([{"start": 0.0, "end": 4.0, "text": text}])[0])


class TestTimes:
    """Holding cues readable, capped, in order and apart."""

    def test_short_cue_is_held_to_the_minimum_when_the_gap_allows(self):
        """A 0.3 s cue is held to 1 s when the next cue is far away."""
        cues = _cues([{"start": 0.0, "end": 0.3, "text": "Hi."}, {"start": 5.0, "end": 6.0, "text": "Later."}])
        assert cues[0]["end"] == 1.0

    @pytest.mark.parametrize(("following", "expected"), [(5.0, 1.2), (1.2, 1.116)], ids=["room", "next cue close"])
    def test_short_cue_is_held_past_the_minimum(self, rule, following, expected):
        """With ``hold``, a short cue gets a fifth more than the minimum, as far as the next cue allows."""
        segments = [{"start": 0.0, "end": 0.3, "text": "Hi."}, {"start": following, "end": 6.0, "text": "Later."}]
        assert _cues(segments)[0]["end"] == 1.0
        rule("hold")
        assert _cues(segments)[0]["end"] == pytest.approx(expected)

    def test_cue_ends_a_gap_before_the_next(self):
        """A cue ends 84 ms before the next one starts."""
        cues = _cues([{"start": 0.0, "end": 3.0, "text": "First line."}, {"start": 3.0, "end": 5.0, "text": "Second line."}])
        assert cues[0]["end"] == pytest.approx(3.0 - 0.084)

    @pytest.mark.parametrize(
        ("end", "following", "expected"),
        [(2.0, 2.4, 2.316), (2.0, 2.7, 2.0), (4.8, 5.3, 4.8)],
        ids=["short pause closed", "longer pause left", "past five seconds left"],
    )
    def test_a_short_pause_between_cues_is_closed(self, rule, end, following, expected):
        """With ``pauses``, a pause of up to 0.5 s doesn't blank the screen, and the next start stays."""
        segments = [{"start": 0.0, "end": end, "text": "First line."}, {"start": following, "end": 8.0, "text": "Second line."}]
        assert _cues(segments)[0]["end"] == end
        rule("pauses")
        cues = _cues(segments)
        assert (cues[0]["end"], cues[1]["start"]) == (pytest.approx(expected), following)

    def test_fast_cue_is_held_toward_the_reading_speed(self):
        """A cue faster than 20 characters per second is held longer."""
        text = "This line has sixty characters and it says so in the test"
        cues = _cues([{"start": 0.0, "end": 1.5, "text": text}])
        assert cues[0]["end"] == pytest.approx(len(text) / 20.0)

    def test_cues_are_sorted_by_start(self):
        """Out-of-order segments come out in order."""
        cues = _cues([{"start": 569.3, "end": 570.3, "text": "Thank you."}, {"start": 554.8, "end": 556.8, "text": "You"}])
        assert [cue["start"] for cue in cues] == [554.8, 569.3]

    def test_no_cue_lasts_longer_than_five_seconds(self):
        """A 24-second segment is capped at 5 s."""
        cues = _cues([{"start": 3792.0, "end": 3815.7, "text": "I gotta get out of here."}])
        assert cues[0]["end"] == 3797.0


class TestMerge:
    """Short one-line cues joined with the next."""

    def test_squeezed_line_is_joined_with_the_next(self):
        """A line the next one leaves under a second for becomes line one of a two-line cue."""
        cues = _cues([{"start": 0.0, "end": 0.5, "text": "Hey."}, {"start": 0.6, "end": 2.0, "text": "What up?"}])
        assert cues == [{"start": 0.0, "end": 2.0, "text": "Hey.\nWhat up?"}]

    def test_lines_with_room_are_not_joined(self):
        """Lines far enough apart stay separate cues."""
        cues = _cues([{"start": 0.0, "end": 0.5, "text": "Hey."}, {"start": 1.5, "end": 2.0, "text": "What up?"}])
        assert len(cues) == 2

    @pytest.mark.parametrize(
        ("start", "text", "expected"),
        [
            (0.2, "You kids gotta repair your kitchen, just like I'm doing.", 1),
            (0.2, "You kids gotta repair your kitchen, just like I'm doing this week and the next.", 2),
            (0.6, "You kids gotta repair your kitchen, just like I'm doing.", 2),
            (0.2, "x" * 43, 2),
        ],
        ids=["gone before it can be read", "too long together", "readable", "a word longer than a line"],
    )
    def test_a_fragment_is_joined_with_a_longer_cue(self, rule, start, text, expected):
        """With ``fragments``, a cue left under 0.4 s shares the two lines of the next one when both fit."""
        segments = [{"start": 0.0, "end": 0.1, "text": "Well..."}, {"start": start, "end": 3.0, "text": text}]
        assert len(_cues(segments)) == 2
        rule("fragments")
        cues = _cues(segments)
        assert len(cues) == expected
        assert " ".join(cue["text"] for cue in cues).split() == ["Well...", *text.split()]

    def test_a_two_line_cue_is_never_joined(self):
        """Only one-line cues are joined, so a joined cue never needs a third line."""
        long = "Was that climbing like a mountain or was that swinging like a ladder"
        cues = _cues([{"start": 0.0, "end": 0.5, "text": long}, {"start": 0.6, "end": 2.0, "text": "What up?"}])
        assert len(cues) == 2

    def test_a_join_that_would_last_over_five_seconds_is_skipped(self):
        """The pair must fit the maximum duration."""
        cues = _cues([{"start": 0.0, "end": 0.5, "text": "Hey."}, {"start": 0.6, "end": 6.0, "text": "What up?"}])
        assert len(cues) == 2

    def test_one_line_requests_are_never_joined(self):
        """With one line per cue there is no room to join."""
        segments = [{"start": 0.0, "end": 0.5, "text": "Hey."}, {"start": 0.6, "end": 2.0, "text": "What up?"}]
        assert len(_cues(segments, lines=1)) == 2


class TestWriters:
    """When the SRT/VTT writers lay out, and when they leave the caller's layout alone."""

    def test_srt_without_width_is_laid_out(self):
        """No line over 42, no cue over 2 lines."""
        with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
            srt = subtitles.generate_srt({"segments": [{"start": 10.0, "end": 20.0, "text": _LONG}]}, default_layout=True)
        blocks = _blocks(srt)
        assert len(blocks) > 1
        assert all(len(line) <= 42 for block in blocks for line in block[2:])
        assert all(len(block) - 2 <= 2 for block in blocks)

    def test_request_width_is_left_exactly_as_asked(self):
        """The caller's own layout wins: no split, no holds, only its wrap."""
        result = {"segments": [{"start": 10.0, "end": 11.0, "text": _LONG}]}
        with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
            laid_out = subtitles.generate_srt(result, max_line_width=60, default_layout=True)
            assert laid_out == subtitles.generate_srt(result, max_line_width=60)

    def test_without_opt_in_output_is_unchanged(self):
        """Callers that did not opt in get one cue per segment."""
        result = {"segments": [{"start": 10.0, "end": 11.0, "text": _LONG}]}
        with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
            srt = subtitles.generate_srt(result)
        assert _blocks(srt) == [["1", "00:00:10,000 --> 00:00:11,000", _LONG]]

    def test_switch_off_restores_one_cue_per_segment(self):
        """SUBTITLE_DEFAULT_LAYOUT=false turns the layout off."""
        result = {"segments": [{"start": 10.0, "end": 11.0, "text": _LONG}]}
        with (
            mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False),
            mock.patch("modules.core.config_subtitles.SUBTITLE_DEFAULT_LAYOUT", False),
        ):
            assert subtitles.generate_srt(result, default_layout=True) == subtitles.generate_srt(result)

    def test_highlighting_is_not_laid_out(self):
        """Word highlighting keeps its one-cue-per-word output."""
        words = [{"word": "Hi", "start": 0.0, "end": 0.2}]
        result = {"segments": [{"start": 0.0, "end": 0.2, "text": "Hi", "words": words}]}
        with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
            laid = subtitles.generate_srt(result, highlight_words=True, default_layout=True)
            assert laid == subtitles.generate_srt(result, highlight_words=True)

    def test_request_line_count_is_kept_with_the_default_width(self):
        """max_line_count=1 without a width gives one-line cues."""
        segments = [{"start": 0.0, "end": 9.0, "text": _LONG}]
        with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
            srt = subtitles.generate_srt({"segments": segments}, max_line_count=1, default_layout=True)
        assert all(len(block) == 3 for block in _blocks(srt))

    def test_vtt_is_laid_out_too(self):
        """VTT gets the same layout."""
        with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
            vtt = subtitles.generate_vtt({"segments": [{"start": 10.0, "end": 20.0, "text": _LONG}]}, default_layout=True)
        assert all(len(line) <= 42 for line in vtt.split("\n"))

    @pytest.mark.parametrize(
        ("params", "fmt", "expected"),
        [
            ({}, "srt", True),
            ({}, "vtt", True),
            ({}, "json", False),
            ({"max_line_width": 42}, "srt", False),
            ({"subtitle_highlight_words": True}, "srt", False),
        ],
    )
    def test_server_lays_out(self, params, fmt, expected):
        """Only SRT/VTT without a width and without highlighting."""
        assert subtitles.server_lays_out(params, fmt) is expected


class TestPromo:
    """The promo card with laid-out cues."""

    def _srt(self, first_start):
        with (
            mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", True),
            mock.patch("modules.core.config.SUBTITLE_PROMO_TEXT", "Made with HolyWhisper"),
            mock.patch("modules.core.config.SUBTITLE_PROMO_DURATION", 3.0),
        ):
            segments = [{"start": first_start, "end": first_start + 2, "text": "Line."}]
            return subtitles.generate_srt({"segments": segments}, default_layout=True)

    def test_promo_ends_where_the_first_line_starts(self):
        """The promo is cut at the first line's start."""
        assert _blocks(self._srt(1.5))[0] == ["1", "00:00:00,000 --> 00:00:01,500", "Made with HolyWhisper"]

    def test_promo_keeps_its_duration_when_there_is_room(self):
        """With room, the promo keeps its 3 s."""
        assert _blocks(self._srt(10.0))[0][1] == "00:00:00,000 --> 00:00:03,000"

    def test_promo_is_left_out_when_speech_starts_at_once(self):
        """Under a second of room leaves the promo out."""
        blocks = _blocks(self._srt(0.4))
        assert blocks[0][2] == "Line."
        assert len(blocks) == 1

    def test_fallback_placeholder_still_follows_the_promo(self):
        """No dialogue: the placeholder comes after the promo, as before."""
        with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", True), mock.patch("modules.core.config.SUBTITLE_PROMO_DURATION", 3.0):
            srt = subtitles.generate_srt({"segments": []}, default_layout=True)
        assert "[No dialogue detected]" in srt
        assert "00:00:03,000 --> 00:00:08,000" in srt


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, _RULES),
        ("", _RULES),
        (" , ", _RULES),
        ("on", _RULES),
        (" Off ", set()),
        ("0", set()),
        (" Pauses ,", {"pauses"}),
        ("hold,fragments", {"hold", "fragments"}),
        ("pauses,pause", {"pauses"}),
        ("sentences", set()),
    ],
    ids=["unset", "empty", "a comma", "on", "off", "0", "spaces and capitals", "two of them", "an unknown name", "a rule that is gone"],
)
def test_the_readability_rules_are_on_unless_switched_off_or_named(monkeypatch, caplog, value, expected):
    """All are on by default, a list switches on just its own, and a name that isn't a rule is left out and named in the log."""
    monkeypatch.delenv("SUBTITLE_READABILITY", raising=False)
    if value is not None:
        monkeypatch.setenv("SUBTITLE_READABILITY", value)
    try:
        assert importlib.reload(config_subtitles).SUBTITLE_READABILITY == expected
    finally:
        monkeypatch.undo()
        importlib.reload(config_subtitles)
    unknown = {"pauses,pause": "pause", "sentences": "sentences"}.get(value)
    assert [f"no rule {unknown}." in record.message for record in caplog.records] == ([True] if unknown else [])


def test_minimum_duration_is_kept_within_the_maximum(monkeypatch):
    """SUBTITLE_MIN_DURATION above SUBTITLE_MAX_DURATION is clamped to it."""
    monkeypatch.setenv("SUBTITLE_MIN_DURATION", "4")
    monkeypatch.setenv("SUBTITLE_MAX_DURATION", "2")
    try:
        reloaded = importlib.reload(config_subtitles)
        assert reloaded.SUBTITLE_MIN_DURATION == 2.0
    finally:
        monkeypatch.undo()
        importlib.reload(config_subtitles)
