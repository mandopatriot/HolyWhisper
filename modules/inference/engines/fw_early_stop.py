"""Search a window once more that FASTER-WHISPER closed early (``FW_EARLY_STOP_SEARCH``).

CTranslate2 ends a window's search once as many answers have ended as there are candidates, five by default, whatever is
still being written. Five versions of one short first line can so win over the whole scene, which has the better score. The
line ends on a single closing stamp, faster-whisper takes that for silence and jumps over the rest of the 30 s.

Such a window, with 8 s or more of its sound left, is searched again from the same encoder output, with eight times the
patience. The second answer is taken when it has a line behind the old stamp, goes on for 3 s or more, passes the library's
own tests and scores better. Every other window keeps its answer.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import threading
from typing import Any, Callable, List, Optional

import numpy as np

from modules.core import config_intel

logger = logging.getLogger(__name__)

LEFT_SEC = 8.0
FURTHER_SEC = 3.0
PATIENCE = 8.0
_EARLIER_SEC = 0.3  # a second search can put the same stamp a little earlier
_FRAMES_PER_SEC = 100
#: What a second search can end with. None of it is worth the film, which has its first answer already.
_FAULTS = (ArithmeticError, AttributeError, LookupError, MemoryError, RuntimeError, TypeError, ValueError)
_WINDOW = threading.local()


def forget_window() -> None:
    """No window's length is known, as before the first one."""
    _WINDOW.seconds = 0.0


def _remember_window(features: Any) -> None:
    """How much sound the window has. The library fills it up to 30 s with zeros, which real sound never is in every band."""
    held = np.flatnonzero(np.asarray(features).any(axis=0))
    _WINDOW.seconds = (int(held[-1]) + 1) / _FRAMES_PER_SEC if held.size else 0.0


def _closing_stamp(tokens: List[int], begin: int) -> Optional[int]:
    """The single stamp that closes an answer, in steps, or None. The library's own test."""
    return tokens[-1] - begin if len(tokens) >= 2 and tokens[-2] < begin <= tokens[-1] else None


def _last_line(tokens: List[int], begin: int, end: float) -> tuple[float, float]:
    """Start and end of the last line with words, in steps. A line without a closing stamp goes on to ``end``."""
    stamps = [max(token - begin, -1) for token in tokens]  # -1 is a word, and stamps never go back
    if -1 not in stamps:
        return 0, 0
    behind = len(stamps) - stamps[::-1].index(-1)
    return max([0, *stamps[:behind]]), [*stamps[behind:], end][0]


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
    return 0.0 if stamp is None else getattr(_WINDOW, "seconds", 0.0) - stamp * step


def _scores_better(first: tuple, second: tuple) -> bool:
    """By the score the search ranks by. A first answer of a higher temperature has another kind of score, and it only came
    up because none of temperature 0 passed."""
    return first[2] > 0 or second[0].scores[0] > first[0].scores[0]


def _goes_on(first: tuple, second: tuple, begin: int, step: float) -> bool:
    stamp = first[0].sequences_ids[0][-1] - begin
    start, end = _last_line(second[0].sequences_ids[0], begin, getattr(_WINDOW, "seconds", 0.0) / step)
    return start >= stamp - _EARLIER_SEC / step and end >= stamp + FURTHER_SEC / step


def _is_better(first: tuple, second: tuple, options: Any, stamps: tuple[int, float]) -> bool:
    return _goes_on(first, second, *stamps) and _passes(second, options) and _scores_better(first, second)


def _can_gain(first: tuple, options: Any) -> bool:
    return options.beam_size > 1 and options.patience < PATIENCE and not _is_silence(first, options)


def _second_search(first: tuple, ask: Callable[[Any], tuple], options: Any, stamps: tuple[int, float]) -> tuple:
    """The better of the first answer and a more patient one, asked for only when the first one closed early."""
    left = _seconds_left(first, *stamps)
    if left < LEFT_SEC:
        return first
    try:
        second = ask(dataclasses.replace(options, patience=PATIENCE, temperatures=[0.0]))
        taken = _is_better(first, second, options, stamps)
    except _FAULTS as error:
        logger.warning("[FasterWhisper] The second search of a window failed, its first answer stays: %r", error)
        return first
    logger.info("[FasterWhisper] A window closed %.1f s early was searched again: %s", left, "taken" if taken else "nothing better")
    return second if taken else first


def listen_on(library_model: Any) -> None:
    """Have faster-whisper's model class search such windows again. On the class, and once, as fw_last_frame does it."""
    generate, encode = getattr(library_model, "generate_with_fallback", None), getattr(library_model, "encode", None)
    if generate is None or encode is None:
        logger.warning("[FasterWhisper] This faster-whisper has no generate_with_fallback or encode, so FW_EARLY_STOP_SEARCH does nothing.")
        return
    if hasattr(generate, "__wrapped__"):
        return

    @functools.wraps(encode)
    def _encode(self: Any, features: Any) -> Any:
        _remember_window(features)
        return encode(self, features)

    @functools.wraps(generate)
    def _generate_with_fallback(self: Any, encoder_output: Any, prompt: Any, tokenizer: Any, options: Any) -> tuple:
        ask = functools.partial(generate, self, encoder_output, prompt, tokenizer)
        first = ask(options)
        if not config_intel.FW_EARLY_STOP_SEARCH or not _can_gain(first, options):
            return first
        return _second_search(first, ask, options, (tokenizer.timestamp_begin, self.time_precision))

    library_model.encode = _encode
    library_model.generate_with_fallback = _generate_with_fallback
