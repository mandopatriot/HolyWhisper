"""redact(): linear time on long adversarial text, and the same redaction as before the fix.

CodeQL found two polynomial regexes here (py/polynomial-redos): _FILENAME_RE retried a long
"a.a.a…" run from every position, and _PATH_RE scanned to the end of the line from every "/".
The text redact() sees is bound for Sentry (breadcrumbs, exception messages).
"""

import time

import pytest

from modules.monitoring import error_reporting

#: (text, redact(text) before the fix): the fix must not change what gets redacted.
SAME_AS_BEFORE = [
    ("failed for private-interview.wav: boom", "failed for [file]: boom"),
    ("x my.show.S01E05.mkv y", "x [file] y"),
    ("path a_b-c.MP4.", "path [file]."),
    ("sub.en.srt and audio.flac", "[file] and [file]"),
    ("not.a.file.txt", "not.a.file.txt"),
    ("name.wavx", "name.wavx"),
    ("(clip.wav)", "([file])"),
    ("'q.mp3'", "'[file]'"),
    ("a.wav.b", "[file].b"),
    ("e=file.json;", "e=[file];"),
    ("v1.2.3.mp4 done", "[file] done"),
    ("failed /data/media/My Show (2020)/Season 1/ep 01.mkv: boom", "failed [path]: boom"),
    ("C:\\Users\\a b\\Videos\\clip.mp4 x", "[path] x"),
    ("open '/tmp/whisper/upload_abc.raw' failed", "open '[path]' failed"),
    ("url http://host/x", "url htt[path]"),
    ("/app/model_cache/temp/tmpq1w2.wav", "[path]"),
    ("no path here", "no path here"),
    ("/a/b c d e f/no-ext then text.", "[path] c d e f[path] then text."),
    ("ratio 3/4 done", "ratio 3[path] done"),
]


@pytest.mark.parametrize(("text", "redacted"), SAME_AS_BEFORE)
def test_redaction_is_unchanged(text, redacted):
    """The 19 sample texts redact exactly as they did with the quadratic patterns."""
    assert error_reporting.redact(text) == redacted


@pytest.mark.parametrize("text", ["a." * 32_000 + "!", "/ " * 32_000, "\\ " * 32_000, "-" * 64_000])
def test_long_adversarial_text_is_redacted_in_linear_time(text):
    """64k characters in under half a second each, with room for a loaded CI runner (tens of ms on dev01).

    The old patterns took about 4 s ("/ " runs) and about a minute ("a.a.a…") on the same input.
    """
    start = time.perf_counter()
    error_reporting.redact(text)
    assert time.perf_counter() - start < 0.5
