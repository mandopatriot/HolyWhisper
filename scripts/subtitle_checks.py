"""Readability checks for a subtitle the service wrote: what WER, which ignores case and punctuation, can't see.

Usage:
    python3 scripts/subtitle_checks.py RUN.srt [--reference HUMAN.srt] [--baseline OTHER_RUN.srt]
                                       [--prompt "TEXT"] [--json]

Checks (each lists the cues it flags):
  lowercase_streams  3 or more cues in a row, each of 3+ words with letters but no capital and none of . , ! ? ; :
                     (a decode window that started mid-sentence and ran on as one stream)
  run_ons            cues covering 3 or more reference cues, or 2 more than 2 s apart (speakers or
                     lines run together); needs --reference
  dropouts           30 s windows where the reference and --baseline each have 4 or more cues and
                     the run at most a quarter of what --baseline has there (dialogue the baseline kept and this run
                     lost); needs --reference and --baseline
  notes_on_spoken    cues marked with music notes where every overlapping reference cue has none;
                     needs a --reference that marks its songs
  prompt_echoes      cues repeating three words in a row of --prompt (a hotwords or initial prompt)
                     where no reference cue within 3 s has them; needs --prompt (and --reference
                     to excuse real speech)

Exit status is 0; the report is for reading, not a gate.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
_TAG = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")  # Unicode letters and digits, with inner apostrophes
_SENTENCE = re.compile(r"[.,!?;:]")
_NOTES = ("♪", "♫")
WINDOW_SEC = 30


def _seconds(parts: Iterable[str]) -> float:
    hours, minutes, secs, millis = (int(x) for x in parts)
    return hours * 3600 + minutes * 60 + secs + millis / 1000


def _cue(block: str) -> Optional[dict]:
    """One SRT block as a cue, or None when it has no timing line."""
    lines = block.strip().split("\n")
    at = next((i for i, line in enumerate(lines) if _TIME.search(line)), None)
    if at is None:
        return None
    times = _TIME.search(lines[at]).groups()
    body = _TAG.sub("", " ".join(line.strip() for line in lines[at:][1:])).strip()
    return {"start": _seconds(times[:4]), "end": _seconds(times[4:]), "text": body}


def parse_srt(text: str) -> list[dict]:
    """Cues as ``{"start", "end", "text"}``, formatting tags removed, lines joined with spaces."""
    return [cue for cue in map(_cue, re.split(r"\n\s*\n", text.strip())) if cue is not None]


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _letters_without_capitals(text: str) -> bool:
    """Lower-case letters and no capital. Scripts without case (Hangul, Arabic) have neither, so never match."""
    return any(ch.islower() for ch in text) and not any(ch.isupper() for ch in text)


def is_lowercase_line(cue: dict) -> bool:
    """Three or more words, letters but no capital (in any script), and no sentence punctuation."""
    text = cue["text"]
    return _letters_without_capitals(text) and not _SENTENCE.search(text) and len(_WORD.findall(text)) >= 3


def lowercase_streams(cues: list[dict], minimum: int = 3) -> list[list[dict]]:
    """Runs of ``minimum`` or more lowercase lines in a row. One alone is usually a continuation line."""
    runs, current = [], []
    for cue in cues + [None]:
        if cue is not None and is_lowercase_line(cue):
            current.append(cue)
            continue
        if len(current) >= minimum:
            runs.append(current)
        current = []
    return runs


def _overlaps(cue: dict, ref: dict) -> bool:
    shared = min(ref["end"], cue["end"]) - max(ref["start"], cue["start"])
    return shared > 0 and shared >= 0.3 * max(ref["end"] - ref["start"], 0.01)


def _is_run_on(cue: dict, reference: list[dict]) -> bool:
    inside = [ref for ref in reference if _overlaps(cue, ref)]
    return len(inside) >= 3 or (len(inside) == 2 and inside[1]["start"] - inside[0]["end"] > 2.0)


def run_ons(cues: list[dict], reference: list[dict]) -> list[dict]:
    """Cues that cover 3 or more reference cues, or 2 reference cues more than 2 s apart."""
    return [cue for cue in cues if _is_run_on(cue, reference)]


def _per_window(cues: list[dict], windows: int) -> list[int]:
    """Cues starting in each 30 s window; cues past the last window are left out, not piled into it."""
    counts = [0] * windows
    for index in (int(cue["start"] // WINDOW_SEC) for cue in cues):
        if 0 <= index < windows:
            counts[index] += 1
    return counts


def _lost(reference: int, run: int, baseline: int) -> bool:
    return reference >= 4 and baseline >= 4 and run <= baseline / 4


def dropouts(cues: list[dict], baseline: list[dict], reference: list[dict]) -> list[float]:
    """Start times of windows where the reference has 4+ cues, the baseline 4+, and the run at most a quarter of the baseline."""
    if not reference:
        return []
    windows = int(max(c["end"] for c in reference) // WINDOW_SEC) + 1
    counts = zip(_per_window(reference, windows), _per_window(cues, windows), _per_window(baseline, windows))
    return [float(i * WINDOW_SEC) for i, (ref, run, base) in enumerate(counts) if _lost(ref, run, base)]


def _has_notes(text: str) -> bool:
    return any(note in text for note in _NOTES)


def _touching(cue: dict, reference: list[dict], margin: float = 0.0) -> list[dict]:
    return [ref for ref in reference if ref["start"] < cue["end"] + margin and ref["end"] > cue["start"] - margin]


def notes_on_spoken(cues: list[dict], reference: list[dict]) -> list[dict]:
    """Cues with music notes where every overlapping reference cue has none."""
    out = []
    for cue in filter(lambda c: _has_notes(c["text"]), cues):
        over = _touching(cue, reference)
        if over and not any(_has_notes(ref["text"]) for ref in over):
            out.append(cue)
    return out


def _three_word_runs(text: str) -> set[str]:
    words = _words(text)
    return {" ".join(trio) for trio in zip(words, words[1:], words[2:])}


def _padded(text: str) -> str:
    return f" {' '.join(_words(text))} "


def _echoes(cue: dict, runs: set[str], reference: list[dict]) -> bool:
    """A prompt run in the cue that no single nearby reference cue has (runs match whole words only)."""
    text = _padded(cue["text"])
    near = [_padded(ref["text"]) for ref in _touching(cue, reference, margin=3.0)]
    return any(f" {run} " in text and not any(f" {run} " in ref for ref in near) for run in runs)


def prompt_echoes(cues: list[dict], prompt: str, reference: Optional[list[dict]] = None) -> list[dict]:
    """Cues repeating three words in a row of ``prompt`` where no reference cue within 3 s has them."""
    runs = _three_word_runs(prompt)
    return [cue for cue in cues if _echoes(cue, runs, reference or [])]


def _clock(seconds: float) -> str:
    tenths = round(seconds * 10)
    hours, rest = divmod(tenths, 36000)
    minutes, rest = divmod(rest, 600)
    return f"{hours}:{minutes:02d}:{rest // 10:02d}.{rest % 10}"


def report(cues: list[dict], reference: Optional[list[dict]] = None, baseline: Optional[list[dict]] = None, prompt: str = "") -> dict:
    """Every check that the given inputs allow, as ``{check: [flagged cue or window start, ...]}``."""
    result: dict = {"cues": len(cues), "lowercase_streams": lowercase_streams(cues)}
    if reference is not None:
        result["run_ons"] = run_ons(cues, reference)
        result["notes_on_spoken"] = notes_on_spoken(cues, reference)
        if baseline is not None:
            result["dropouts"] = dropouts(cues, baseline, reference)
    if prompt:
        result["prompt_echoes"] = prompt_echoes(cues, prompt, reference)
    return result


def describe(item) -> str:
    """One flagged item as a short line: a window start, a run of cues, or one cue."""
    if isinstance(item, float):
        return f"{_clock(item)} window"
    if isinstance(item, list):
        return f"{_clock(item[0]['start'])} {len(item)} cues: {item[0]['text'][:60]}"
    return f"{_clock(item['start'])} {item['text'][:70]}"


def _load(path: Optional[str]) -> Optional[list[dict]]:
    return parse_srt(Path(path).read_text(encoding="utf-8-sig", errors="replace")) if path else None


def main(argv: Optional[list[str]] = None) -> int:
    """Print the checks for one SRT, as text or ``--json``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("run")
    parser.add_argument("--reference")
    parser.add_argument("--baseline")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = report(_load(args.run), _load(args.reference), _load(args.baseline), args.prompt)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    print(f"cues: {result.pop('cues')}")
    for check, items in result.items():
        print(f"{check}: {len(items)}")
        for item in items[:10]:
            print(f"  {describe(item)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
