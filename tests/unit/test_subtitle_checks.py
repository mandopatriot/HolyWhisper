"""scripts/subtitle_checks.py: each readability check on small, hand-made subtitles."""

import json

from scripts import subtitle_checks as checks

SRT = """1
00:00:01,000 --> 00:00:03,000
<i>Hello there.</i>

2
00:01:01,500 --> 00:01:02,250
second line

no timing here
"""


def _cue(start, end, text):
    return {"start": float(start), "end": float(end), "text": text}


def test_parse_srt_reads_times_and_strips_tags():
    """Times become seconds, tags go, and blocks without a timing line are skipped."""
    assert checks.parse_srt(SRT) == [_cue(1, 3, "Hello there."), _cue(61.5, 62.25, "second line")]


def test_lowercase_streams_need_three_lowercase_lines_in_a_row():
    """A lone continuation line isn't a stream; three unpunctuated lowercase lines are."""
    lines = ["every old boat needs paint", "you lent me that cup", "why haven't you stopped"]
    stream = [_cue(i, i + 1, text) for i, text in enumerate(lines)]
    assert checks.lowercase_streams(stream) == [stream]
    assert not checks.lowercase_streams(stream[:2] + [_cue(5, 6, "This is personal.")] + stream[2:])


def test_a_line_with_a_capital_punctuation_or_few_words_is_not_lowercase():
    """Capitals, sentence punctuation or under three words each rule a line out."""
    assert not checks.is_lowercase_line(_cue(0, 1, "every Old boat needs"))
    assert not checks.is_lowercase_line(_cue(0, 1, "every old boat, needs"))
    assert not checks.is_lowercase_line(_cue(0, 1, "oh no"))


def test_run_ons_cover_three_reference_lines_or_two_far_apart():
    """One cue spanning several reference lines is a run-on; one matching a line is not."""
    reference = [_cue(0, 2, "A."), _cue(2.5, 4, "B."), _cue(4.5, 6, "C."), _cue(20, 21, "D."), _cue(24, 25, "E.")]
    flagged = checks.run_ons([_cue(0, 6, "a b c"), _cue(20, 25, "d e"), _cue(0, 2, "a")], reference)
    assert [c["text"] for c in flagged] == ["a b c", "d e"]


def test_dropouts_are_windows_the_baseline_kept_and_the_run_lost():
    """A window with 4 reference cues and 4 baseline cues but none in the run is a dropout."""
    reference = [_cue(t, t + 1, "x") for t in (31, 35, 40, 45)]
    baseline = list(reference)
    assert checks.dropouts([], baseline, reference) == [30.0]
    assert not checks.dropouts(baseline, baseline, reference)
    assert not checks.dropouts([], [], [])


def test_notes_on_spoken_need_a_reference_without_notes():
    """A ♪ cue over a spoken reference line is flagged; over a sung one, or nothing, it isn't."""
    reference = [_cue(0, 2, "Hey, Anna!"), _cue(5, 7, "♪ Rain on the window ♪")]
    cues = [_cue(0, 2, "♪ Hey, Anna! ♪"), _cue(5, 7, "♪ Rain on the window ♪"), _cue(9, 10, "♪ la ♪"), _cue(0, 2, "Hey")]
    assert checks.notes_on_spoken(cues, reference) == [cues[0]]


def test_prompt_echoes_are_excused_when_the_reference_says_it_too():
    """Three prompt words in a row count as an echo unless a nearby reference cue has them."""
    prompt = "Yes. What's that? I don't know, sir!"
    cues = [_cue(10, 12, "I don't know, sir."), _cue(40, 41, "I don't care.")]
    assert checks.prompt_echoes(cues, prompt) == [cues[0]]
    assert not checks.prompt_echoes(cues, prompt, [_cue(11, 12, "I don't know, sir!")])


def test_report_runs_only_the_checks_its_inputs_allow():
    """Without a reference or prompt only the lowercase check runs; with all inputs, every check does."""
    cues = [_cue(0, 1, "Hello.")]
    assert set(checks.report(cues)) == {"cues", "lowercase_streams"}
    full = checks.report(cues, reference=cues, baseline=cues, prompt="one two three")
    assert set(full) == {"cues", "lowercase_streams", "run_ons", "notes_on_spoken", "dropouts", "prompt_echoes"}


def test_main_prints_counts_and_examples(tmp_path, capsys):
    """The text report names each check with its count and the first flagged cues."""
    run = tmp_path / "run.srt"
    blocks = [
        "1\n00:00:00,000 --> 00:00:01,000\nevery old boat needs",
        "2\n00:00:01,000 --> 00:00:02,000\nyou lent me that",
        "3\n00:00:02,000 --> 00:00:03,000\nwhy have you stopped",
    ]
    run.write_text("\n\n".join(blocks) + "\n")
    ref = tmp_path / "ref.srt"
    ref.write_text(SRT)
    assert checks.main([str(run), "--reference", str(ref), "--baseline", str(ref), "--prompt", "you lent me"]) == 0
    out = capsys.readouterr().out
    assert "cues: 3" in out and "lowercase_streams: 1" in out and "0:00:00.0 3 cues: every old boat needs" in out
    assert "prompt_echoes: 1" in out and "dropouts: 0" in out


def test_main_json(tmp_path, capsys):
    """--json prints the whole report as JSON."""
    run = tmp_path / "run.srt"
    run.write_text(SRT)
    assert checks.main([str(run), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"cues": 2, "lowercase_streams": []}


def test_describe_formats_windows_runs_and_cues():
    """A window start, a run of cues and a single cue each read as a time and a short text."""
    assert checks.describe(90.0) == "0:01:30.0 window"
    assert checks.describe([_cue(3661, 3662, "abc")]) == "1:01:01.0 1 cues: abc"
    assert checks.describe(_cue(5, 6, "xyz")) == "0:00:05.0 xyz"


def test_prompt_echoes_match_whole_words_only():
    """A prompt run inside longer words ("ha car is" against "a car is") is not an echo."""
    assert not checks.prompt_echoes([_cue(0, 1, "Ha car is here.")], "A car is red.")
    assert checks.prompt_echoes([_cue(0, 1, "A car is here.")], "A car is red.")


def test_capitals_and_words_in_any_script_count():
    """An accented capital is a capital, and accented words are words."""
    assert not checks.is_lowercase_line(_cue(0, 1, "Éste es mi coche"))
    assert checks.is_lowercase_line(_cue(0, 1, "éste es mi coche"))
    assert checks.prompt_echoes([_cue(0, 1, "Él está aquí ahora")], "él está aquí")


def test_cues_past_the_reference_do_not_count_in_the_last_window():
    """A run or baseline cue after the reference ends is ignored, not added to the final window."""
    reference = [_cue(t, t + 1, "x") for t in (1, 5, 10, 15)]
    late = [_cue(500, 501, "y")] * 8
    assert checks.dropouts([], reference + late, reference) == [0.0]
    assert checks.dropouts(late, reference, reference) == [0.0]


def test_clock_rounds_before_splitting():
    """59.97 s is 0:01:00.0, not 0:00:60.0."""
    assert checks.describe(_cue(59.97, 61, "x")).startswith("0:01:00.0 ")
    assert checks.describe(3599.96).startswith("1:00:00.0 ")


def test_scripts_without_case_are_not_lowercase_streams():
    """Hangul and Arabic have letters but no case: never a lowercase line."""
    assert not checks.is_lowercase_line(_cue(0, 1, "안녕하세요 반갑습니다 정말로"))
    assert not checks.is_lowercase_line(_cue(0, 1, "مرحبا كيف حالك اليوم"))


def test_an_echo_split_across_two_reference_cues_is_not_excused():
    """Each nearby reference cue is checked on its own: words split over two cues don't excuse an echo."""
    reference = [_cue(10, 11, "I don't"), _cue(11, 12, "know, sir.")]
    cue = _cue(10, 12, "I don't know, sir.")
    assert checks.prompt_echoes([cue], "I don't know, sir!", reference) == [cue]
