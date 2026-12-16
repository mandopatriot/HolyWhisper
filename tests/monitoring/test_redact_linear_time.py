"""redact(): linear time on long adversarial text, and the same redaction as before the fix.

CodeQL found two polynomial regexes here (py/polynomial-redos): _FILENAME_RE retried a long
"a.a.a…" run from every position, and _PATH_RE scanned to the end of the line from every "/".
The text redact() sees is bound for Sentry (breadcrumbs, exception messages).
"""

import random
import re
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


@pytest.mark.parametrize("text", ["a." * 64_000 + "!", "/ " * 64_000, "\\ " * 64_000, "-" * 128_000])
def test_long_adversarial_text_is_redacted_in_linear_time(text):
    """128k characters in under 2 s, generous for a loaded runner: the scan takes tens of ms on dev01.

    The old patterns took about 16 s ("/ " runs) and minutes ("a.a.a…") on the same input, so a
    quadratic regression still fails clearly.
    """
    start = time.perf_counter()
    error_reporting.redact(text)
    assert time.perf_counter() - start < 2.0


def test_a_long_path_with_spaces_is_redacted_whole():
    """No length limit: a 500-character path with spaces goes up to its extension, as before."""
    text = "failed /media/" + "My Very Long Folder Name/" * 20 + "private-record.txt done"
    assert error_reporting.redact(text) == "failed [path] done"


#: The single regex the path scan replaces; it is only safe on short text.
_PATH_REGEX = re.compile(r"(?:[A-Za-z]:)?[\\/](?:[^'\"\n]*?\.[A-Za-z0-9]{1,5}\b|[^\s'\"]+)")


def test_the_path_scan_matches_the_regex_it_replaces():
    """On 5,000 random short strings of path characters, the scan redacts exactly what the regex did."""
    rng = random.Random(7)
    alphabet = "/\\ .aB1:'\"\nC_-xyz.mkvWAV"
    for _ in range(5_000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        assert error_reporting.redact_paths(text) == _PATH_REGEX.sub("[path]", text), repr(text)
