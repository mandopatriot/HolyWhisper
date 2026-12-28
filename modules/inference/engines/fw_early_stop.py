"""Search a window once more that FASTER-WHISPER closed early (``FW_EARLY_STOP_SEARCH``).

CTranslate2 ends a window's search once as many answers have ended as there are candidates, five by default, whatever is
still being written. Five versions of one short first line can so win over the whole scene, which has the better score. The
line ends on a single closing stamp, faster-whisper takes that for silence and jumps over the rest of the 30 s.

Such a window, with 8 s or more of its sound left, is searched again from the same encoder output, with eight times the
patience. When the second answer has a line behind the old stamp, goes on for 3 s or more, passes the library's own tests
and scores better, its lines behind that stamp are added to the first answer.

Nothing else changes. The first answer's lines keep their words and their times. The joined answer ends on a single stamp
as well, so the next window begins where it would have begun, and it is handed the same end of the last word as before.
The second search draws nothing by lot, so answers of a higher temperature further on stay the same too.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import logging
import re
import threading
from typing import Any, Callable, List, NamedTuple, Optional

import numpy as np

from modules.core import config_intel

logger = logging.getLogger(__name__)

LEFT_SEC = 8.0
FURTHER_SEC = 3.0
PATIENCE = 8.0
_EARLIER_SEC = 0.3  # a second search can put the same stamp a little earlier
_FRAMES_PER_SEC = 100
_REPEAT_WORDS = 3
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_METHODS = ("generate_with_fallback", "encode", "add_word_timestamps")
#: What a second search can end with. None of it is worth the film, which has its first answer already.
_FAULTS = (ArithmeticError, AttributeError, LookupError, MemoryError, RuntimeError, TypeError, ValueError)


class _Window(threading.local):
    """The window this thread decodes. Before the first one its length isn't known, and nothing was added to it."""

    seconds = 0.0
    kept = 0  # tokens of the first answer, when lines were added behind them
    ends: tuple = (None, None)  # where the last word ended with the added lines, and where without them

    def first_lines(self, lines: List[dict]) -> List[dict]:
        """The first answer's lines, when others were added behind them."""
        held = itertools.accumulate(len(line["tokens"]) for line in lines)
        return [dict(line) for line, so_far in zip(lines, held) if so_far <= self.kept]

    def end_without_added(self, last_end: float) -> float:
        """Where the last word ended before this window, had nothing been added to the one before."""
        with_added, without = self.ends
        return without if last_end == with_added else last_end


_WINDOW = _Window()


class _Joined(NamedTuple):
    """What the library reads of an answer: the first one's, with the second one's lines at the end of its tokens."""

    sequences_ids: List[List[int]]
    scores: List[float]
    no_speech_prob: float


def _remember_window(features: Any) -> None:
    """How much sound the window has. The library fills it up to 30 s with zeros, which real sound never is in every band."""
    held = np.flatnonzero(np.asarray(features).any(axis=0))
    _WINDOW.seconds = (int(held[-1]) + 1) / _FRAMES_PER_SEC if held.size else 0.0


def _closing_stamp(tokens: List[int], begin: int) -> Optional[int]:
    """The single stamp that closes an answer, in steps, or None. The library's own test."""
    return tokens[-1] - begin if len(tokens) >= 2 and tokens[-2] < begin <= tokens[-1] else None


def _closed_lines(tokens: List[int], begin: int) -> List[List[int]]:
    """The answer's lines with words that begin and end on a stamp, with both of them."""
    lines, line = [], []
    for token in tokens:
        line.append(token)
        if token >= begin:
            if len(line) > 2 and line[0] >= begin:
                lines.append(line)
            line = [token]
    return lines


def _passes(answer: tuple, options: Any) -> bool:
    """Whether the library would have been content with the answer: sure enough, and no loop."""
    _result, logprob, _temperature, ratio = answer
    sure = options.log_prob_threshold is None or logprob >= options.log_prob_threshold
    return sure and (options.compression_ratio_threshold is None or ratio <= options.compression_ratio_threshold)


def _is_silence(answer: tuple, options: Any) -> bool:
    """Whether the library drops the window's text as silence."""
    if options.no_speech_threshold is None or answer[0].no_speech_prob <= options.no_speech_threshold:
        return False
    return options.log_prob_threshold is None or answer[1] <= options.log_prob_threshold


def _seconds_left(answer: tuple, begin: int, step: float) -> float:
    """Sound behind the single stamp that closes the answer, 0 when it ends another way."""
    stamp = _closing_stamp(answer[0].sequences_ids[0], begin)
    return 0.0 if stamp is None else _WINDOW.seconds - stamp * step


def _scores_better(first: tuple, second: tuple) -> bool:
    """By the score the search ranks by. A first answer of a higher temperature has another kind of score, and it only came
    up because none of temperature 0 passed."""
    return first[2] > 0 or second[0].scores[0] > first[0].scores[0]


def _words(lines: List[List[int]], tokenizer: Any) -> List[str]:
    return [word for line in lines for word in _WORD.findall(tokenizer.decode(line[1:-1]).lower())]


def _repeats(lines: List[List[int]], before: List[List[int]], tokenizer: Any) -> bool:
    """Whether the first line only says again what the last one before it ends or begins with. Up to two words are often said twice."""
    said, had = _words(lines[:1], tokenizer), _words(before[-1:], tokenizer)
    size = len(said)
    return size >= _REPEAT_WORDS and said in (had[:size], had[-size:])


def _lines_behind(today: List[int], tokens: List[int], tokenizer: Any, earliest: float) -> List[List[int]]:
    """The lines that begin at today's last stamp or later and end behind it, but not one that only repeats today's last line.

    A line that begins before the stamp stays out whole: its first words are in today's answer already, and there are no word
    times yet to cut it at. So does a line the window's end cuts off, which has no closing stamp."""
    begin = tokenizer.timestamp_begin
    lines = [line for line in _closed_lines(tokens, begin) if line[0] >= earliest and line[-1] > today[-1]]
    return lines[1:] if _repeats(lines, _closed_lines(today, begin), tokenizer) else lines


def _new_lines(first: tuple, second: tuple, tokenizer: Any, step: float) -> List[int]:
    """The tokens of the second answer's lines behind the first one's stamp, none when they end less than 3 s behind it."""
    today = first[0].sequences_ids[0]
    lines = _lines_behind(today, second[0].sequences_ids[0], tokenizer, today[-1] - _EARLIER_SEC / step)
    if not lines or lines[-1][-1] < today[-1] + FURTHER_SEC / step:
        return []
    lines[0][0] = max(lines[0][0], today[-1])
    return [token for line in lines for token in line]


def _better_lines(first: tuple, second: tuple, options: Any, tokenizer: Any, step: float) -> List[int]:
    return _new_lines(first, second, tokenizer, step) if _passes(second, options) and _scores_better(first, second) else []


def _join(first: tuple, lines: List[int], begin: int) -> tuple:
    """The library begins an answer of one line with the window, whatever its stamp says, and does so no longer when more follow."""
    result, *judged = first
    today = list(result.sequences_ids[0])
    if not any(min(pair) >= begin for pair in zip(today, today[1:])):
        today[: today[0] >= begin] = [begin]  # in the place of its opening stamp, or before the first word without one
    _WINDOW.kept = len(today)
    return _Joined([[*today, *lines]], result.scores, result.no_speech_prob), *judged


def _can_gain(first: tuple, options: Any) -> bool:
    return options.beam_size > 1 and options.patience < PATIENCE and not _is_silence(first, options)


def _second_search(first: tuple, ask: Callable[[Any], tuple], options: Any, tokenizer: Any, step: float) -> tuple:
    """The first answer, with the lines of a more patient one behind it when it closed early and that one is better."""
    left = _seconds_left(first, tokenizer.timestamp_begin, step)
    if left < LEFT_SEC:
        return first
    try:
        second = ask(dataclasses.replace(options, patience=PATIENCE, temperatures=[0.0]))
        lines = _better_lines(first, second, options, tokenizer, step)
        answer = _join(first, lines, tokenizer.timestamp_begin) if lines else first
    except _FAULTS as error:
        logger.warning("[FasterWhisper] The second search of a window failed, its first answer stays: %r", error)
        return first
    logger.info("[FasterWhisper] A window closed %.1f s early was searched again: %s", left, "taken" if lines else "nothing better")
    return answer


def _last_word_end(lines: List[dict]) -> float:
    """As the library finds it, the last line's end when no line has words."""
    return next((words[-1]["end"] for words in (line["words"] for line in reversed(lines)) if words), lines[-1]["end"])


def _time_words(timed: Callable, segments: List[List[dict]], last_end: float) -> Any:
    """Time a window's words. The first answer's lines are timed by themselves, as they are without the added ones."""
    last_end = _WINDOW.end_without_added(last_end)
    today = _WINDOW.first_lines(segments[0]) if _WINDOW.kept else []
    if today:
        timed([today], last_end)
    got = timed(segments, last_end)
    if today:
        segments[0][: len(today)] = today
        _WINDOW.ends = _last_word_end(segments[0]), _last_word_end(today)
    return got


def listen_on(library_model: Any) -> None:
    """Have faster-whisper's model class search such windows again. On the class, and once, as fw_last_frame does it."""
    generate, encode, time_words = (getattr(library_model, name, None) for name in _METHODS)
    if None in (generate, encode, time_words):
        logger.warning("[FasterWhisper] This faster-whisper lacks one of %s, so FW_EARLY_STOP_SEARCH does nothing.", ", ".join(_METHODS))
        return
    if hasattr(generate, "__wrapped__"):
        return

    @functools.wraps(encode)
    def _encode(self: Any, features: Any) -> Any:
        _remember_window(features)
        return encode(self, features)

    @functools.wraps(generate)
    def _generate_with_fallback(self: Any, encoder_output: Any, prompt: Any, tokenizer: Any, options: Any) -> tuple:
        _WINDOW.kept = 0
        ask = functools.partial(generate, self, encoder_output, prompt, tokenizer)
        first = ask(options)
        if not config_intel.FW_EARLY_STOP_SEARCH or not _can_gain(first, options):
            return first
        return _second_search(first, ask, options, tokenizer, self.time_precision)

    @functools.wraps(time_words)
    def _add_word_timestamps(self: Any, segments: list, *args: Any, **kwargs: Any) -> Any:
        if "last_speech_timestamp" not in kwargs:  # not the library's window by window way, which gives it by name
            return time_words(self, segments, *args, **kwargs)

        def _timed(lines: list, last_end: float) -> Any:
            return time_words(self, lines, *args, **{**kwargs, "last_speech_timestamp": last_end})

        return _time_words(_timed, segments, kwargs["last_speech_timestamp"])

    library_model.encode = _encode
    library_model.generate_with_fallback = _generate_with_fallback
    library_model.add_word_timestamps = _add_word_timestamps
