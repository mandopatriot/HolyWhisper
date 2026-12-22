"""The answers of /v1/audio/* follow OpenAI's documented shapes, and those of /asr stay what they were."""

from __future__ import annotations

import copy
import io
from typing import Any
from unittest import mock

import pytest

from modules.core import utils
from tests.conftest import FlaskCompatibleClient
from tests.integration.conftest import mock_asr_manager_for_transcription

TRANSCRIPTIONS = "/v1/audio/transcriptions"
TRANSLATIONS = "/v1/audio/translations"
PLAIN = "Guten Morgen. Wie geht es dir?"
SRT = "1\n00:00:00,500 --> 00:00:02,000\nGuten Morgen.\n\n2\n00:00:02,500 --> 00:00:04,250\nWie geht es dir?\n"
VTT = "WEBVTT\n\n1\n00:00:00.500 --> 00:00:02.000\nGuten Morgen.\n\n2\n00:00:02.500 --> 00:00:04.250\nWie geht es dir?\n"
TXT = "Guten Morgen.\nWie geht es dir?"
TSV = "start\tend\ttext\n500\t2000\tGuten Morgen.\n2500\t4250\tWie geht es dir?"


def _result(words: bool = False) -> dict[str, Any]:
    """A transcript as model_manager.run_transcription returns it, with the SRT as its ``text``."""
    segments: list[dict[str, Any]] = [
        {"start": 0.5, "end": 2.0, "text": "Guten Morgen."},
        {"start": 2.5, "end": 4.25, "text": "Wie geht es dir?"},
    ]
    if words:
        segments[0]["words"] = [
            {"start": 0.5, "end": 0.9, "word": " Guten", "probability": 0.98},
            {"start": 0.9, "end": 2.0, "word": " Morgen.", "probability": 0.97},
        ]
    result = {
        "segments": segments,
        "language": "de",
        "language_probability": 0.99,
        "video_duration_sec": 5.5,
        "performance": {"queue_sec": 0.0, "isolation_sec": 0.0, "inference_sec": 1.2},
    }
    return result | {"text": utils.generate_srt(result)}


@pytest.fixture(name="post")
def fixture_post(bazarr_client: FlaskCompatibleClient):
    """Upload a film to a route, with the engine's result given."""

    def _post(path: str, result: dict[str, Any] | None = None, **form: str):
        with (
            mock.patch("modules.core.utils.convert_to_wav", return_value="/tmp/converted.wav"),
            mock.patch("modules.core.config_subtitles.SUBTITLE_READABILITY", frozenset()),  # the cues keep the result's times
            mock.patch("modules.api.routes.asr.model_manager") as manager,
        ):
            mock_asr_manager_for_transcription(manager, result=_result() if result is None else result)
            upload = {"file": (io.BytesIO(b"RIFF" + b"\x00" * 40), "film.wav")}
            return bazarr_client.post(path, data=upload | form, content_type="multipart/form-data")

    return _post


@pytest.mark.parametrize("path", [TRANSCRIPTIONS, TRANSLATIONS])
@pytest.mark.parametrize("form", [{}, {"response_format": ""}, {"response_format": "json"}, {"output": "json"}])
def test_the_openai_routes_answer_json_with_plain_text(post, path, form):
    """JSON is the default, and its text is the transcript in one line, without numbers and times."""
    response = post(path, **form)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == _result() | {"text": PLAIN}


@pytest.mark.parametrize("requested", ["diarized_json", "bogus"])
def test_an_unknown_format_is_the_routes_default(post, requested):
    """A format the server doesn't know gives JSON, which is what a client of these routes can read."""
    assert post(TRANSCRIPTIONS, response_format=requested).json()["text"] == PLAIN


@pytest.mark.parametrize("path,task,language", [(TRANSCRIPTIONS, "transcribe", "german"), (TRANSLATIONS, "translate", "english")])
@pytest.mark.parametrize("requested", ["verbose_json", "Verbose_JSON"])
def test_verbose_json_has_the_documented_fields(post, path, task, language, requested):
    """task, the language's name (a translation's is always English), duration, text and numbered segments."""
    answer = post(path, response_format=requested).json()
    assert (answer["task"], answer["language"], answer["duration"], answer["text"]) == (task, language, 5.5, PLAIN)
    assert answer["segments"] == [
        {"id": 0, "start": 0.5, "end": 2.0, "text": "Guten Morgen."},
        {"id": 1, "start": 2.5, "end": 4.25, "text": "Wie geht es dir?"},
    ]
    assert "words" not in answer


def test_verbose_json_knows_a_translation_however_the_task_is_spelled(post):
    """The engine translates for "Translate" too, so the answer has to say so."""
    answer = post(TRANSCRIPTIONS, response_format="verbose_json", task=" Translate").json()
    assert (answer["task"], answer["language"]) == ("translate", "english")


def test_verbose_json_lists_the_words_when_there_are_any(post):
    """Word times are in one list beside the segments too, each word without its leading space."""
    answer = post(TRANSCRIPTIONS, _result(words=True), response_format="verbose_json", word_timestamps="true").json()
    assert answer["words"] == [{"word": "Guten", "start": 0.5, "end": 0.9}, {"word": "Morgen.", "start": 0.9, "end": 2.0}]


def test_verbose_json_keeps_a_language_code_without_a_name(post):
    """A code that isn't in the language table is passed on, and a missing one is an empty string, never null."""
    assert post(TRANSCRIPTIONS, _result() | {"language": "xx"}, response_format="verbose_json").json()["language"] == "xx"
    assert post(TRANSCRIPTIONS, _result() | {"language": None}, response_format="verbose_json").json()["language"] == ""


@pytest.mark.parametrize(
    "lines,text",
    [
        (["もうすぐだよ。", "ほら、あれ小学校だよ", "新しい学校だよ"], "もうすぐだよ。ほら、あれ小学校だよ新しい学校だよ"),
        (["お前これ知ってるかい?", "いえ!", "ハクの本です…", "「ごめん」"], "お前これ知ってるかい?いえ!ハクの本です…「ごめん」"),
        (["敏捷的棕色狐狸", "跳过了懒惰的狗。", "𠮷野家"], "敏捷的棕色狐狸跳过了懒惰的狗。𠮷野家"),
        (["วันนี้อากาศดีมากเลยนะครับ", "เมื่อคืนคุณทำอะไรอยู่"], "วันนี้อากาศดีมากเลยนะครับ เมื่อคืนคุณทำอะไรอยู่"),
        (["ສະບາຍດີ", "ຂອບໃຈ"], "ສະບາຍດີ ຂອບໃຈ"),
        (["សួស្តី", "អរគុណ"], "សួស្តី អរគុណ"),
        (["မင်္ဂလာပါ", "ကျေးဇူးပါ"], "မင်္ဂလာပါ ကျေးဇူးပါ"),
        (["맞지?", "아니야", "학교에 가요"], "맞지? 아니야 학교에 가요"),
        (["これは Python", "です", "OK", "Yes", "はい"], "これは Python です OK Yes はい"),
        (["もう 明かりが入った", "急いで"], "もう 明かりが入った急いで"),
    ],
    ids=["ja", "ja-half-width", "zh", "th-space", "lo-space", "km-space", "my-space", "ko-space", "latin-space", "own-space-stays"],
)
def test_japanese_and_chinese_lines_are_joined_without_a_space(post, lines, text):
    """A space there would be one no such text has. Thai and its neighbours have one between sentences, so they keep it."""
    result = _result() | {"segments": [{"start": float(i), "end": i + 0.9, "text": line} for i, line in enumerate(lines)]}
    assert post(TRANSCRIPTIONS, result).json()["text"] == text


def test_sung_lines_keep_the_space_between_their_notes(post):
    """The note that closes a sung line isn't run together with the one that opens the next."""
    segments = [{"start": float(i), "end": i + 0.9, "text": "いつも何度でも", "sung": True} for i in range(2)]
    text = post(TRANSCRIPTIONS, _result() | {"segments": segments}).json()["text"]
    assert text == "♪ いつも何度でも ♪ ♪ いつも何度でも ♪"


def test_a_file_without_speech_has_an_empty_text(post):
    """No "[No dialogue detected]" cue: the text is empty, as OpenAI's is."""
    silent = _result() | {"segments": []}
    assert post(TRANSCRIPTIONS, silent | {"text": utils.generate_srt(silent)}).json()["text"] == ""


def test_the_result_itself_keeps_the_srt(post):
    """The task history holds the same dict, and its download is the SRT."""
    result = _result(words=True)
    before = copy.deepcopy(result)
    post(TRANSCRIPTIONS, result, response_format="verbose_json")
    assert result == before


@pytest.mark.parametrize("path", [TRANSCRIPTIONS, TRANSLATIONS])
@pytest.mark.parametrize(
    "form,body", [({"response_format": "srt"}, SRT), ({"response_format": "vtt"}, VTT), ({"response_format": "text"}, TXT)]
)
def test_the_text_formats_are_not_json(post, path, form, body):
    """srt, vtt and text are the bare text, also when asked for with this server's own ``output``."""
    renamed = {"output": "txt" if form["response_format"] == "text" else form["response_format"]}
    for sent in (form, renamed):
        response = post(path, **sent)
        assert response.headers["content-type"] == "text/plain; charset=utf-8"
        assert response.data.decode() == body


@pytest.mark.parametrize(
    "form,extension,body",
    [({}, "srt", SRT), ({"output": "srt"}, "srt", SRT), ({"output": "bogus"}, "srt", SRT)]
    + [({"output": "vtt"}, "vtt", VTT), ({"output": "txt"}, "txt", TXT), ({"output": "tsv"}, "tsv", TSV)],
)
def test_asr_text_answers_are_unchanged(post, form, extension, body):
    """/asr serves Bazarr and the Whisper Subtitles plugin: SRT by default, and exactly these bytes."""
    response = post("/asr", **form)
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert f'.de-ai.{extension}"' in response.headers["content-disposition"]
    assert response.data.decode() == body


@pytest.mark.parametrize("form", [{"output": "json"}, {"response_format": "json"}, {"response_format": "verbose_json"}])
def test_asr_json_is_unchanged(post, form):
    """/asr's JSON is the engine's result as it is: ``text`` holds the SRT, and no OpenAI field is added."""
    answer = post("/asr", _result(words=True), **form).json()
    assert answer == _result(words=True)
    assert answer["text"] == SRT
