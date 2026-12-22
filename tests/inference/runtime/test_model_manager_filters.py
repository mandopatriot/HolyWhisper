"""Tests for model_manager post-processing filters."""

from unittest import mock

from modules.inference.runtime import model_manager


def test_post_process_silence_threshold():
    """Test that low probability segments are dropped."""
    # Mock config
    with mock.patch("modules.core.config.HALLUCINATION_SILENCE_THRESHOLD", 0.85):
        with mock.patch("modules.core.config.HALLUCINATION_PHRASES", []):
            segments = [
                {"text": "Normal speech", "probability": 0.90},
                {"text": "Ghost noise", "probability": 0.80},
                {"text": "Clear speech", "probability": 0.99},
            ]
            result = {"segments": segments}

            processed = model_manager._post_process_results(result, "dummy")

            assert [segment["text"] for segment in processed["segments"]] == ["Normal speech", "Clear speech"]


def test_post_process_repetition_threshold():
    """A run reaching the threshold collapses to its first segment; a shorter run is kept whole."""
    with mock.patch("modules.core.config.HALLUCINATION_REPETITION_THRESHOLD", 3):
        with mock.patch("modules.core.config.HALLUCINATION_PHRASES", []):
            segments = [
                {"start": 0.0, "text": "Loop", "probability": 0.9},
                {"start": 1.0, "text": "loop.", "probability": 0.9},
                {"start": 2.0, "text": "Loop!", "probability": 0.9},
                {"start": 3.0, "text": "Break", "probability": 0.9},
                {"start": 4.0, "text": "No!", "probability": 0.9},
                {"start": 5.0, "text": "No!", "probability": 0.9},
            ]
            processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [(seg["start"], seg["text"]) for seg in processed["segments"]] == [(0.0, "Loop"), (3.0, "Break"), (4.0, "No!"), (5.0, "No!")]


def test_post_process_collapses_a_greedy_loop_to_one_segment():
    """The A380 shape: fifteen "I'm sorry." at one-second spacing leave one segment, times unchanged."""
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", []):
        segments = [{"start": 555.42 + i, "end": 556.42 + i, "text": "I'm sorry.", "probability": 0.9} for i in range(15)]
        segments.append({"start": 600.0, "end": 601.0, "text": "Real line.", "probability": 0.9})
        processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [(seg["start"], seg["end"], seg["text"]) for seg in processed["segments"]] == [
        (555.42, 556.42, "I'm sorry."),
        (600.0, 601.0, "Real line."),
    ]


def test_post_process_runs_count_across_dropped_segments():
    """A filtered segment between copies does not split the run, since it never reaches the output."""
    with mock.patch("modules.core.config.HALLUCINATION_REPETITION_THRESHOLD", 3):
        with mock.patch("modules.core.config.HALLUCINATION_PHRASES", ["subtitles by"]):
            segments = [
                {"text": "you", "probability": 0.9},
                {"end": 12.0, "text": "Subtitles by someone", "probability": 0.9},
                {"text": "you", "probability": 0.9},
                {"text": "You.", "probability": 0.9},
            ]
            processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [seg["text"] for seg in processed["segments"]] == ["you"]


def test_post_process_threshold_below_two_is_treated_as_two():
    """A threshold of 1 is clamped to 2, which collapses a doubled line as well."""
    with mock.patch("modules.core.config.HALLUCINATION_REPETITION_THRESHOLD", 1):
        with mock.patch("modules.core.config.HALLUCINATION_PHRASES", []):
            segments = [{"text": "A", "probability": 0.9}, {"text": "B", "probability": 0.9}, {"text": "B", "probability": 0.9}]
            processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [seg["text"] for seg in processed["segments"]] == ["A", "B"]


def test_post_process_symbol_only_text_compares_raw():
    """Text with no letters or digits is compared as written, so different symbols are not one run."""
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", []):
        segments = [{"text": "♪", "probability": 0.9}, {"text": "♪♪", "probability": 0.9}, {"text": "♪", "probability": 0.9}]
        processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [seg["text"] for seg in processed["segments"]] == ["♪", "♪♪", "♪"]


def test_post_process_phrases():
    """Test that known hallucination phrases are dropped."""
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", ["bad phrase"]):
        segments = [
            {"text": "Good text", "probability": 0.9},
            {"end": 10.0, "text": "Bad phrase", "probability": 0.9},
            {"end": 10.0, "text": "Bad phrase here", "probability": 0.9},
        ]
        result = {"segments": segments}

        processed = model_manager._post_process_results(result, "dummy")

        # Both phrase hits are dropped whole: "Bad phrase here" contains the phrase.
        assert [segment["text"] for segment in processed["segments"]] == ["Good text"]


def test_post_process_drops_only_outros_nobody_took_that_long_to_say():
    """Real lines with a stock phrase stay; an outro stretched over dialogue or music goes."""
    real = [
        (2.0, "Bye bye, Miss American Pie, he sang to her."),
        (2.0, "Thanks for watching."),
        (14.0, "À bientôt, Marie. N'oublie pas le médecin."),
    ]
    invented = [(18.1, "Thank you for watching—and I'll see you in the next video."), (10.0, "Abonați-vă la canal!")]
    segments = [{"end": end, "text": text, "probability": 0.9} for end, text in real + invented]
    processed = model_manager._post_process_results({"segments": segments}, "dummy")
    assert [seg["text"] for seg in processed["segments"]] == [text for _, text in real]


def test_post_process_drops_segments_left_without_text():
    """A filtered or empty segment leaves the result, words and all, instead of becoming an empty cue."""
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", ["bad phrase"]):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "Kept", "probability": 0.9, "words": [{"word": "Kept"}]},
            {"start": 1.0, "end": 12.0, "text": "Bad phrase", "probability": 0.9, "words": [{"word": "Bad"}]},
            {"start": 2.0, "end": 3.0, "text": "   ", "probability": 0.9},
            {"start": 3.0, "end": 4.0, "text": "Also kept", "probability": 0.9},
        ]
        processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [(seg["start"], seg["text"]) for seg in processed["segments"]] == [(0.0, "Kept"), (3.0, "Also kept")]
    assert processed["segments"][0]["words"] == [{"word": "Kept"}]


def test_post_process_dropping_every_segment_leaves_an_empty_list():
    """When every segment is filtered the list is empty, so the writers fall back to their placeholder."""
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", ["you"]):
        processed = model_manager._post_process_results({"segments": [{"end": 30.0, "text": "you", "probability": 0.9}]}, "dummy")

    assert processed["segments"] == []


def test_post_process_punctuation_inside_words_is_ignored():
    """Hyphens and apostrophes are removed, not turned into word breaks, before comparing."""
    with (
        mock.patch("modules.core.config.HALLUCINATION_PHRASES", []),
        mock.patch("modules.core.config.HALLUCINATION_REPETITION_THRESHOLD", 3),
    ):
        segments = [
            {"text": "hello-world", "probability": 0.9},
            {"text": "helloworld", "probability": 0.9},
            {"text": "Hello world", "probability": 0.9},
        ]
        processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [seg["text"] for seg in processed["segments"]] == ["hello-world", "helloworld", "Hello world"]


def test_post_process_collapse_log_has_no_transcript_text(caplog):
    """The service log records how many segments were collapsed, never what was said."""
    with (
        mock.patch("modules.core.config.HALLUCINATION_REPETITION_THRESHOLD", 3),
        mock.patch("modules.core.config.HALLUCINATION_PHRASES", []),
        caplog.at_level("INFO"),
    ):
        segments = [{"text": "Secret phrase", "probability": 0.9} for _ in range(3)]
        model_manager._post_process_results({"segments": segments}, "dummy")

    assert "Collapsed a run of 3 identical segments to one" in caplog.text
    assert "Secret phrase" not in caplog.text


def test_post_process_drops_punctuation_only_segments():
    """A "." or "..." segment is as empty as a blank one; a music note is not."""
    with (
        mock.patch("modules.core.config.HALLUCINATION_PHRASES", []),
        mock.patch("modules.core.config.HALLUCINATION_SILENCE_THRESHOLD", 0.5),
    ):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "Real.", "probability": 0.9},
            {"start": 1.0, "end": 30.0, "text": ".", "probability": 0.9},
            {"start": 30.0, "end": 31.0, "text": " ... ", "probability": 0.9},
            {"start": 31.0, "end": 32.0, "text": "♪", "probability": 0.9},
            {"start": 32.0, "end": 33.0, "text": "42", "probability": 0.9},
        ]
        processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [seg["text"] for seg in processed["segments"]] == ["Real.", "♪", "42"]
