"""Search a window once more that FASTER-WHISPER closed early (``FW_EARLY_STOP_SEARCH``).

CTranslate2 ends a window's search once as many answers have ended as there are candidates, five by default, whatever is
still being written. Five versions of one short first line can so win over the whole scene, which has the better score. The
line ends on a single closing stamp, faster-whisper takes that for silence and jumps over the rest of the 30 s.

Such a window, with 8 s or more of its sound left, is searched again from the same encoder output, with five candidates and
eight times the patience, whatever the first search had. When the second answer has a line behind the old stamp, goes on for
3 s or more, passes the library's own tests and scores better, its lines behind that stamp are added to the first answer.
Unless the model was unsure of them: with a mean word certainty under 0.70 none is, as laughter once became a sentence.

Nothing else changes. The first answer's lines keep their words and their times, only its last line ends earlier when it
would reach into the first added one, or takes the times it has together with them when its last word was found too late.
The joined answer ends on a single stamp as well, so the next window begins where it would have begun, and it is handed the
same end of the last word as before. The second search draws nothing by lot, so answers of a higher temperature further on
stay the same too.
By itself it's on for large-v3-turbo on the processor, where it was measured (switch).
The added lines are marked, and fw_added_lines leads them around the lowercase repair. What that decodes isn't searched again.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import logging
import re
import threading
from typing import Any, Callable, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np

from modules.core import config_intel, whisper_family
from modules.inference.engines.fw_added_lines import AddedTokens, ShownTokens
from modules.inference.engines.worker_runtime import before_next_piece

logger = logging.getLogger(__name__)

LEFT_SEC = 8.0
FURTHER_SEC = 3.0
CANDIDATES = 5
PATIENCE = 8.0
MIN_CERTAINTY = 0.70
_ROOM_SEC = 0.3  # a second search can put the same stamp a little earlier, and the last one a little behind the sound
_FRAMES_PER_SEC = 100
_REPEAT_WORDS = 3
_LAST_LETTERS = 12  # about three words, and it also works where words aren't written apart
_NO_LETTER = re.compile(r"[\W_]+")
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_METHODS = ("generate_with_fallback", "encode", "add_word_timestamps")
#: What a second search can end with. None of it is worth the film, which has its first answer already.
_FAULTS = (ArithmeticError, AttributeError, LookupError, MemoryError, RuntimeError, TypeError, ValueError)
_WINDOW = threading.local()


@dataclasses.dataclass
class _Added:
    """What was added, kept with the tokenizer: the library makes one for each call, so nothing decoded in between mixes in."""

    today: int = 0  # how many lines the first answer has, when others were added behind them
    ends: tuple = (None, None)  # where the last word ended with the added lines, and where without them
    left: float = 0.0  # the sound behind the first answer's stamp, for the log


class _Joined(NamedTuple):
    """What the library reads of an answer: the first one's, with the second one's lines at the end of its tokens."""

    sequences_ids: List[List[int]]
    scores: List[float]
    no_speech_prob: float


@contextlib.contextmanager
def nothing_searched_again() -> Iterator[None]:
    """For what the lowercase repair decodes: its lines replace today's, so they have to be the ones it gets without the search."""
    before = getattr(_WINDOW, "resting", False)
    _WINDOW.resting = True
    try:
        yield
    finally:
        _WINDOW.resting = before


def _seconds() -> float:
    """How much sound the window has, 0 before the first one."""
    return getattr(_WINDOW, "seconds", 0.0)


def _remember_window(features: Any) -> None:
    """How much sound the window has. The library fills it up to 30 s with zeros, which real sound never is in every band."""
    held = np.flatnonzero(np.asarray(features).any(axis=0))
    _WINDOW.seconds = (int(held[-1]) + 1) / _FRAMES_PER_SEC if held.size else 0.0


def _closing_stamp(tokens: List[int], begin: int) -> Optional[int]:
    """The single stamp that closes an answer, in steps, or None. The library's own test."""
    return tokens[-1] - begin if len(tokens) >= 2 and tokens[-2] < begin <= tokens[-1] else None


class _Line(NamedTuple):
    """A line of an answer: the stamp it begins on, its words' tokens and the stamp it ends on. And where it stands there."""

    tokens: List[int]
    place: int


def _closed_lines(tokens: List[int], begin: int) -> List[_Line]:
    """The answer's lines with words that begin and end on a stamp."""
    stamps = [place for place, token in enumerate(tokens) if token >= begin]
    return [_Line(tokens[slice(first, last + 1)], first) for first, last in itertools.pairwise(stamps) if last - first > 1]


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
    """Sound behind the single stamp that closes the answer, 0 when it ends another way. A stamp of 0 closes nothing."""
    stamp = _closing_stamp(answer[0].sequences_ids[0], begin)
    return _seconds() - stamp * step if stamp else 0.0


def _scores_better(first: tuple, second: tuple) -> bool:
    """By the score the search ranks by. A first answer of a higher temperature has another kind of score, and it only came
    up because none of temperature 0 passed."""
    return first[2] > 0 or second[0].scores[0] > first[0].scores[0]


def _words(lines: List[_Line], tokenizer: Any) -> List[str]:
    return [word for line in lines for word in _WORD.findall(tokenizer.decode(line.tokens[1:-1]).lower())]


def _repeats(lines: List[_Line], before: List[_Line], tokenizer: Any) -> bool:
    """Whether the first line only says again what the last one before it ends or begins with. Up to two words are often said twice."""
    said, had = _words(lines[:1], tokenizer), _words(before[-1:], tokenizer)
    size = len(said)
    return size >= _REPEAT_WORDS and said in (had[:size], had[-size:])


def _letters(tokens: List[int], tokenizer: Any) -> str:
    begin = tokenizer.timestamp_begin
    return _NO_LETTER.sub("", tokenizer.decode([token for token in tokens if token < begin]).lower())


def _said_until(today: List[int], tokens: List[int], tokenizer: Any) -> Optional[int]:
    """How many of the second answer's letters today's words take up, or None when it words their end otherwise.

    Today's last letters have to come up at about the same place again, a tenth and up to three letters more or less, fewer
    after a very short answer: a "yes" further on is another one."""
    had, said = _letters(today, tokenizer), _letters(tokens, tokenizer)
    last = had[-_LAST_LETTERS:]
    ends = [found.end(1) for found in re.finditer(f"(?=({last}))", said)] if last else []
    end = min(ends, key=lambda place: abs(place - len(had)), default=None)
    return end if end is not None and abs(end - len(had)) <= min(3, len(had) // 3) + len(had) / 10 else None


def _is_new(line: _Line, today: List[int], tokens: List[int], tokenizer: Any, room: float) -> bool:
    """Whether today's answer lacks the line. By its words, when the second answer has today's last ones, else by the stamp."""
    until = _said_until(today, tokens, tokenizer)
    if until is None:
        return line.tokens[0] >= today[-1] - room
    return len(_letters(tokens[: line.place], tokenizer)) >= until


def _without_repeats(lines: List[_Line], before: List[_Line], tokenizer: Any) -> List[_Line]:
    """Not the first line when it only repeats today's last one, nor any before the first that says something else than that:
    fw_added_lines leaves those out, and today's line would have made room for nothing."""
    rest = lines[1:] if _repeats(lines, before, tokenizer) else lines
    said = _letters(before[-1].tokens, tokenizer) if before else ""
    return list(itertools.dropwhile(lambda line: said and _letters(line.tokens, tokenizer) == said, rest))


def _lines_behind(today: List[int], tokens: List[int], tokenizer: Any, step: float) -> List[_Line]:
    """The lines with nothing of today's answer in them that end behind its last stamp.

    A line with some of today's words stays out whole: there are no word times yet to cut it at. So does a line the window's end
    cuts off, which has no closing stamp, one that ends behind the sound, and one that only repeats today's last line."""
    begin, room = tokenizer.timestamp_begin, _ROOM_SEC / step
    sound_ends = begin + _seconds() / step + room

    def _wanted(line: _Line) -> bool:
        return today[-1] < line.tokens[-1] <= sound_ends and _is_new(line, today, tokens, tokenizer, room)

    return _without_repeats(list(filter(_wanted, _closed_lines(tokens, begin))), _closed_lines(today, begin), tokenizer)


def _new_lines(first: tuple, second: tuple, tokenizer: Any, step: float) -> List[int]:
    """The tokens of the second answer's lines behind the first one's stamp, none when they end less than 3 s behind it."""
    today = first[0].sequences_ids[0]
    lines = [line.tokens for line in _lines_behind(today, second[0].sequences_ids[0], tokenizer, step)]
    if not lines or lines[-1][-1] < today[-1] + FURTHER_SEC / step:
        return []
    lines[0][0] = max(lines[0][0], today[-1])
    return list(itertools.chain.from_iterable(lines))


def _better_lines(first: tuple, second: tuple, options: Any, tokenizer: Any, step: float) -> List[int]:
    return _new_lines(first, second, tokenizer, step) if _passes(second, options) and _scores_better(first, second) else []


def _join(first: tuple, lines: List[int], tokenizer: Any) -> tuple:
    """The library begins an answer of one line with the window, whatever its stamp says, and does so no longer when more follow."""
    result, *judged = first
    begin, today = tokenizer.timestamp_begin, list(result.sequences_ids[0])
    pairs = sum(min(pair) >= begin for pair in zip(today, today[1:]))
    if not pairs:
        today[: today[0] >= begin] = [begin]  # in the place of its opening stamp, or before the first word without one
    tokenizer.early_stop.today = pairs + 1
    return _Joined([[*today, *lines]], result.scores, result.no_speech_prob), *judged


def _keeps_its_word(options: Any) -> bool:
    """With word times only: without them a line over a pause the VAD took out would stand for all of it. And not with two
    options the server never sets: the added lines would change the next window's prompt, or its start."""
    return options.word_timestamps and not options.condition_on_previous_text and options.hallucination_silence_threshold is None


def _can_gain(first: tuple, options: Any) -> bool:
    """Whether a second search would wait for more answers than the first one did, and may be used."""
    less = options.beam_size * options.patience < CANDIDATES * PATIENCE
    return less and not _is_silence(first, options) and _keeps_its_word(options)


def _tell(left: float, outcome: str) -> None:
    logger.info("[FasterWhisper] A window closed %.1f s early was searched again: %s", left, outcome)


def _second_search(first: tuple, ask: Callable[[Any], tuple], options: Any, tokenizer: Any, step: float) -> tuple:
    """The first answer, with the lines of a more patient one behind it when it closed early and that one is better."""
    left = _seconds_left(first, tokenizer.timestamp_begin, step)
    if left < LEFT_SEC:
        return first
    before_next_piece(1, wait=0)  # ends a worker's stream here when its job was paused or cancelled: its parent waits 30 s for that
    try:
        second = ask(dataclasses.replace(options, beam_size=CANDIDATES, patience=PATIENCE, temperatures=[0.0]))
        if lines := _better_lines(first, second, options, tokenizer, step):
            tokenizer.early_stop.left = left  # what comes of them shows once the words have their times
            return _join(first, lines, tokenizer)
    except _FAULTS as error:
        logger.warning("[FasterWhisper] The second search of a window failed, its first answer stays: %r", error)
        return first
    _tell(left, "nothing better")
    return first


def _last_word_end(lines: List[dict]) -> float:
    """As the library finds it, the last line's end when no line has words."""
    return next((words[-1]["end"] for words in (line["words"] for line in reversed(lines)) if words), lines[-1]["end"])


def _last_start(line: dict) -> float:
    """Where the line's last word begins, or the line when it has none."""
    return max([line["start"], *(word["start"] for word in line["words"])])


def _end_before(line: dict, start: float) -> dict:
    """The line, ending where the first added one begins at the latest."""
    words = [{**word, "end": min(word["end"], start)} for word in line["words"]]
    return {**line, "words": words, "end": min(line["end"], start)}


def _start_after(line: dict, end: float) -> dict:
    """The line, beginning where the one before it ends at the earliest."""
    words = [{**word, "start": max(word["start"], end), "end": max(word["end"], end)} for word in line["words"]]
    return {**line, "words": words, "start": max(line["start"], end), "end": max(line["end"], end)}


def _has_length(line: dict) -> bool:
    """The library drops a line that ends where it begins."""
    return line["start"] < line["end"]


def _behind_the_others(today: List[dict], together: dict) -> dict:
    """Today's last line with the times it has together with the added ones, behind the line before it and its last word."""
    before = today[-2:-1]
    return _start_after(together, max(before[0]["end"], _last_word_end(before))) if before else together


def _with_room(today: List[dict], together: dict, start: float) -> Optional[dict]:
    """Today's last line as it's shown before an added one that begins at ``start``, or None when there's no room for it.

    The two timings don't know of each other. When today's last word even begins behind the first added line, that word was
    found too late, and its line takes the times it has with the others, unless that leaves it no length."""
    choices = [today[-1], *filter(_has_length, [_behind_the_others(today, together)])]
    last = next((line for line in choices if _last_start(line) < start), None)
    return last and _end_before(last, start)


def _certainty(lines: List[dict]) -> float:
    """How sure the model was of the lines' words, on average, 0 without any."""
    sure = [word["probability"] for line in lines for word in line["words"]]
    return sum(sure) / len(sure) if sure else 0.0


def _why_left_out(added: List[dict], shown: Optional[dict]) -> str:
    """What speaks against the added lines once they have their times, nothing when they're taken."""
    if not added:
        return "left out, its lines have no length"
    if (sure := _certainty(added)) < MIN_CERTAINTY:
        return f"left out, its words are too unsure ({sure:.2f})"
    return "" if shown else "left out, no room behind the last line"


def _todays_last(line: dict, shown: dict) -> List[dict]:
    """The line as it is without the added ones. When it has to make room, it's there before that too, the way it's shown
    with them: fw_added_lines keeps one of the two."""
    return [line] if shown == line else [{**shown, "tokens": ShownTokens(shown["tokens"])}, line]


def _side_by_side(today: List[dict], timed_together: List[dict], state: _Added) -> List[dict]:
    """Today's lines as they were timed alone, then the added ones, or today's by themselves."""
    size = len(today)
    added = list(filter(_has_length, timed_together[size:]))
    shown = _with_room(today, timed_together[size - 1], added[0]["start"]) if added else None
    against = _why_left_out(added, shown)
    _tell(state.left, against or "taken")
    if against:
        return today
    return [*today[:-1], *_todays_last(today[-1], shown), *({**line, "tokens": AddedTokens(line["tokens"])} for line in added)]


def _time_words(timed: Callable, window: List[dict], last_end: float, state: _Added) -> None:
    """Time a window lines were added to. Today's are timed by themselves, as they are without the others."""
    today = [dict(line) for line in window[: state.today]]
    timed([today], last_end)
    try:
        timed([window], last_end)
        window[:] = _side_by_side(today, window, state)
    except _FAULTS as error:
        logger.warning("[FasterWhisper] The added lines of a window couldn't be timed and stay out: %r", error)
        window[:] = today
    state.ends = _last_word_end(window), _last_word_end(today)


def _wanted(device: str, model_id: str) -> Tuple[bool, str]:
    """Whether a model searches such windows again, and why."""
    if config_intel.FW_EARLY_STOP_SEARCH is not None:
        return config_intel.FW_EARLY_STOP_SEARCH, "it's set so"
    if str(device).upper() != "CPU":
        return False, f"it isn't set to true or false, and by itself it's on only on the processor, not on {device}"
    if not whisper_family.is_turbo(model_id):
        return False, "it isn't set to true or false, and by itself it's on only for large-v3-turbo, which this model isn't known to be"
    return True, "it isn't set to true or false, and this is large-v3-turbo on the processor"


def switch(model: Any, device: str, model_id: str) -> None:
    """Decide it for a loaded model, once, and tell the log. ``device`` is where the model really runs."""
    wanted, why = _wanted(device, model_id)
    if wanted and not hasattr(getattr(type(model), _METHODS[0], None), "__wrapped__"):
        wanted, why = False, "this faster-whisper lacks a method it needs"
    model.searches_early_stops = wanted
    logger.info("[FasterWhisper] FW_EARLY_STOP_SEARCH is %s: %s.", "on" if wanted else "off", why)


def searches(model: Any) -> bool:
    """What :func:`switch` decided for this model."""
    return getattr(model, "searches_early_stops", False) is True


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
        tokenizer.early_stop = _Added(ends=getattr(tokenizer, "early_stop", _Added()).ends)
        ask = functools.partial(generate, self, encoder_output, prompt, tokenizer)
        first = ask(options)
        if not searches(self) or getattr(_WINDOW, "resting", False) or not _can_gain(first, options):
            return first
        return _second_search(first, ask, options, tokenizer, self.time_precision)

    @functools.wraps(time_words)
    def _add_word_timestamps(self: Any, segments: list, tokenizer: Any, *args: Any, **kwargs: Any) -> Any:
        def _timed(lines: list, last_end: float) -> Any:
            return time_words(self, lines, tokenizer, *args, **{**kwargs, "last_speech_timestamp": last_end})

        state = getattr(tokenizer, "early_stop", None)
        if state is None or "last_speech_timestamp" not in kwargs:  # only the library's window by window way gives it by name
            return time_words(self, segments, tokenizer, *args, **kwargs)
        with_added, without = state.ends
        last_end = without if kwargs["last_speech_timestamp"] == with_added else kwargs["last_speech_timestamp"]
        return _time_words(_timed, segments[0], last_end, state) if state.today else _timed(segments, last_end)

    library_model.encode = _encode
    library_model.generate_with_fallback = _generate_with_fallback
    library_model.add_word_timestamps = _add_word_timestamps
