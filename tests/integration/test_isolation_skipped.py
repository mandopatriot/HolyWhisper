"""A client can see that its transcript was made from the original sound, although vocal isolation was asked for."""

from __future__ import annotations

import errno
import io
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.api.routes import asr, system
from modules.core import utils
from modules.inference import scheduler
from modules.inference.pipeline.preprocessing import stems
from modules.inference.runtime import model_manager

SELECTIVE = "modules.inference.pipeline.selective_isolation"
FULL = OSError(errno.ENOSPC, "No space left on device", "/data/tmp/Secret Film")


def _converts_nothing(path):
    stems.note_isolation_skipped(path, stems.CONVERSION_FAILED)


def _outside(path):
    stems.skip_if_stem_refused(stems.StemOutsideServiceFoldersError("/media/Secret Film"), path)


def _disk_full(_path):
    stems.skip_if_disk_is_full(FULL)


def _fails(path):
    stems.give_up(path, RuntimeError("no room for /media/Secret Film"), "[UVR] Processing failed on CPU")


def _is_separated(_path):
    return "/tmp/vocals.wav"


@pytest.fixture(name="ask")
def fixture_ask():
    """Send a request through the routes and the real pipeline. Only the engine and the separations are stand-ins.

    ``separations`` are the outcomes of the separations in turn. Gives the answer, and the task as /status showed it
    during the decode.
    """
    app = FastAPI()
    app.include_router(asr.router)
    app.include_router(system.router)
    client = TestClient(app)

    def _ask(*separations, route="/asr", separator=True, **query):
        outcomes, shown = list(separations), []

        def preprocess_audio(path, **_kwargs):
            return outcomes.pop(0)(path) or path

        def transcribe(*_args, **_kwargs):
            shown.extend(system.status()["tasks"])
            return [SimpleNamespace(start=0.0, end=1.0, text=" Hello there", words=None)], info

        info = SimpleNamespace(language="en", language_probability=0.9, duration=40.0)
        manager = mock.Mock(preprocess_audio=preprocess_audio, separator=None, device_type="CPU") if separator else None
        model_manager.MODEL_POOL["CPU"] = mock.Mock(engine_type="INTEL-WHISPER", model_id="m", transcribe=transcribe)
        scheduler.STATE.engine_initialized = True
        with (
            mock.patch.object(utils, "convert_to_wav", return_value="/tmp/converted.wav"),
            mock.patch.object(model_manager, "_resolve_preprocessor_for_unit", return_value=manager),
            mock.patch.object(model_manager.translation_swap, "enabled", return_value=False),
            mock.patch.object(model_manager.speech_check, "drop_unspoken_stock_phrases", side_effect=lambda segments, _path: segments),
        ):
            upload = {"file": ("Secret Film.wav", io.BytesIO(b"RIFF" + b"\x00" * 40))}
            answer = client.post(route, params={"language": "en", "output": "json"} | query, files=upload)
        assert answer.status_code == 200, answer.text
        assert not outcomes, "every separation ran"
        return answer, shown[0]

    return _ask


@pytest.mark.parametrize(
    ("separation", "word"),
    [
        (_disk_full, "disk_full"),
        (_converts_nothing, "conversion_failed"),
        (_outside, "separation_failed"),
        (_fails, "separation_failed"),
    ],
)
def test_the_answer_and_the_status_say_why_the_isolation_was_skipped(ask, separation, word):
    """Both have one of the fixed words, and nothing of the reason itself, which can name a folder."""
    answer, task = ask(separation, clean_audio="true")
    assert (answer.json()["isolation_skipped"], task["isolation_skipped"]) == (word, word)
    assert "Secret Film" not in answer.text
    assert "isolation_skip_reason" not in task and task["isolation"] == "skipped"


def test_a_unit_without_a_separator_is_named_too(ask):
    """Nothing said so before: the original sound was transcribed without a line in the log or the history."""
    answer, task = ask(separator=False, clean_audio="true")
    assert (answer.json()["isolation_skipped"], task["isolation_skipped"]) == ("no_separator", "no_separator")
    assert scheduler.history_manager.get_history()[0]["isolation_skip_reason"] == stems.NO_SEPARATOR


@pytest.mark.parametrize("route", ["/v1/audio/transcriptions", "/v1/audio/translations"])
@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
def test_the_openai_routes_have_it_as_an_extra_field(ask, route, response_format):
    """Like the rest of the server's own JSON. A translation is isolated the same way."""
    answer, _ = ask(_fails, route=route, clean_audio="true", output=response_format)
    assert answer.json()["isolation_skipped"] == "separation_failed"


@pytest.mark.parametrize("query", [{"clean_audio": "true"}, {"clean_audio": "false"}])
def test_an_answer_without_a_skip_is_as_before(ask, query):
    """The isolation ran, or nobody asked for it: the same fields as in 2.2."""
    answer, task = ask(*([_is_separated] if query["clean_audio"] == "true" else []), **query)
    assert list(answer.json()) == [
        "text",
        "segments",
        "language",
        "language_probability",
        "video_duration_sec",
        "segment_languages",
        "performance",
    ]
    assert "isolation_skipped" not in task


@pytest.mark.parametrize("output", ["srt", "vtt", "txt", "tsv"])
def test_the_subtitles_do_not_change(ask, output):
    """The body is the same whether the isolation ran or not, and so are the headers (the file's name is made up per upload)."""
    ran, _ = ask(_is_separated, clean_audio="true", output=output)
    failed, _ = ask(_fails, clean_audio="true", output=output)
    assert (failed.content, list(failed.headers)) == (ran.content, list(ran.headers))


def _music(*seconds):
    steps = np.zeros((40, 3))
    steps[list(seconds), 2] = 0.8
    return mock.patch(f"{SELECTIVE}.sound_tagger.tags", return_value=steps)


@pytest.fixture(name="selective")
def fixture_selective():
    """Selective isolation with stand-ins for the tagger, the cut and the splice."""
    with (
        mock.patch(f"{SELECTIVE}.sung_models.tagger_weights", return_value={}),
        mock.patch(f"{SELECTIVE}.vad.decode_audio", return_value=np.zeros(40 * 16000, dtype=np.float32)),
        mock.patch(f"{SELECTIVE}._cut"),
        mock.patch(f"{SELECTIVE}._splice_to_file", return_value="/tmp/spliced.wav") as splice,
    ):
        yield splice


@pytest.mark.parametrize(
    ("music", "separations"),
    [((), []), ((10,), [_is_separated]), ((10,), [_fails, _is_separated])],
    ids=["no music", "stretches", "the whole file after the stretches failed"],
)
@pytest.mark.usefixtures("selective")
def test_selective_isolation_that_did_its_job_is_no_skip(ask, music, separations):
    """A file without music isn't isolated and rightly so. After failed stretches the whole file counts."""
    # What an earlier isolation of this request, such as language detection's, left behind.
    with _music(*music), mock.patch.object(model_manager.sung_lines, "tag_early", side_effect=lambda *_args: _earlier_skip()):
        answer, task = ask(*separations, clean_audio="true", selective_isolation="0.5")
    assert "isolation_skipped" not in answer.json() and "isolation_skipped" not in task


def _earlier_skip():
    stems.skip_if_disk_is_full(FULL)
    assert stems.take_isolation_skip()


@pytest.mark.usefixtures("selective")
def test_selective_isolation_gives_the_last_reason(ask):
    """The stretches failed, then the whole file didn't fit on the disk."""
    with _music(10):
        answer, _ = ask(_fails, _disk_full, clean_audio="true", selective_isolation="0.5")
    assert answer.json()["isolation_skipped"] == "disk_full"


def test_a_disk_that_fills_up_at_the_splice_is_a_skip(ask, selective):
    """The separation itself went well, but its stretches never reached the transcript."""
    selective.side_effect = FULL
    with _music(10):
        answer, task = ask(_is_separated, clean_audio="true", selective_isolation="0.5")
    assert (answer.json()["isolation_skipped"], task["isolation_skipped"]) == ("disk_full", "disk_full")
