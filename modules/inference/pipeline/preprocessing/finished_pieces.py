"""The finished pieces of a film's vocal isolation, kept for its next start (``UVR_KEEP_PIECES``).

A film whose isolation runs in the worker process gives it up for a language detection, and starts it again afterwards. It
starts again too when the worker dies or the card fails. audio-separator deletes its pieces each time. So every finished
piece is put aside here, its sound and its voice, as hard links in the job's own folder. That takes no room and no time.

A later start cuts the film again and compares the sounds. It takes a voice only when the sound is the same, byte for byte,
and was isolated with the same model and settings. The unit isn't compared: a film goes on with another one only when its
card fails, and the log says so.

The request names each start and hands the name to the worker. By it the request sees whether this start has put a new
piece aside, for only then the film may be interrupted again (``resumable_decode``).
"""

import contextlib
import hashlib
import importlib.metadata
import logging
import os
import shutil
from collections import Counter

from modules.core import config, config_uvr, utils

logger = logging.getLogger(__name__)

FOLDER = "finished-pieces"
#: In the folder while the last start hasn't failed: it paused, or it has the whole voice.
_NO_FAILURE = "no failure"
_UNFINISHED = "unfinished"
_SOUND = "sound"
_VOICE = "voice"


def for_worker(job_dir: str | None) -> dict[str, str]:
    """What the worker is told of a start: the path that the names of its pieces begin with. Nothing when they aren't kept."""
    if not config_uvr.UVR_KEEP_PIECES or not job_dir:
        return {}
    context = utils.THREAD_CONTEXT
    context.finished_pieces_starts = getattr(context, "finished_pieces_starts", 0) + 1
    context.finished_pieces = os.path.join(job_dir, FOLDER, f"{context.finished_pieces_starts:04d}-")
    context.finished_pieces_before = len(_all_in(os.path.join(job_dir, FOLDER)))
    return {"pieces": context.finished_pieces}


def are_kept() -> bool:
    """Whether this job keeps its finished pieces, as far as the request knows."""
    return bool(getattr(utils.THREAD_CONTEXT, "finished_pieces", None))


def if_kept(words: str, otherwise: str = "") -> str:
    """The words for the log."""
    return words if are_kept() else otherwise


def this_start_has_one() -> bool:
    """Whether a new piece of this start is aside. Never without hard links, or when the film has one piece.

    After a failure the last piece is made again. That one isn't new: a film whose worker dies at the same place each time would
    be interrupted for ever.
    """
    if not are_kept():
        return False
    folder, start = os.path.split(utils.THREAD_CONTEXT.finished_pieces)
    names = _all_in(folder)
    return len(names) > utils.THREAD_CONTEXT.finished_pieces_before and any(name.startswith(start) for name in names)


def speed(audio_dur: float, dur: float) -> str:
    """The last isolation's speed for the log. ``dur`` is only its last start's time, so with pieces from an earlier one there's none."""
    taken = getattr(utils.THREAD_CONTEXT, "uvr_pieces_taken", 0)
    return f"not known, {taken} pieces were finished before" if taken else f"{audio_dur / dur if dur > 0 else 0.0:.2f}x"


@contextlib.contextmanager
def removed_afterwards():
    """However the isolation ends, nothing needs its pieces after it. Without this they would stay until the job's end."""
    try:
        yield
    finally:
        if are_kept():
            shutil.rmtree(os.path.dirname(utils.THREAD_CONTEXT.finished_pieces), ignore_errors=True)
            utils.THREAD_CONTEXT.finished_pieces = None


def not_made_twice(make):
    """audio-separator's step for one file. A piece that is there from an earlier start isn't isolated again."""

    def separate_file(path, custom_output_names=None):
        pieces = getattr(utils.THREAD_CONTEXT, "uvr_pieces", None)
        if pieces is None or path == pieces.film:
            return make(path, custom_output_names)
        return pieces.take(path) or pieces.keep(path, make(path, custom_output_names))

    return separate_file


@contextlib.contextmanager
def of_film(separator, film: str, job):
    """Keep and take pieces while audio-separator goes through ``film``. The caller holds the separator's lock.

    ``job`` hears of it when a part of the voice comes from the processor.

    So a second start gets here only after the piece that was running at the pause is done and put aside too.
    """
    context = utils.THREAD_CONTEXT
    context.uvr_pieces_taken = 0
    if not are_kept():
        yield
        return
    context.uvr_pieces, yield_cb = _Pieces(separator, film, context.finished_pieces), context.uvr_yield_cb
    context.uvr_yield_cb = context.uvr_pieces.no_failure_in(yield_cb)
    try:
        yield
        context.uvr_pieces.mark_no_failure()
        context.uvr_pieces.tell_units(job)
    finally:
        context.uvr_pieces_taken = context.uvr_pieces.tell_taken()
        context.uvr_pieces, context.uvr_yield_cb = None, yield_cb


class _Pieces:
    """One start's pieces. A piece is a folder: its name says when, how and on what it was made, and later the sound's checksum."""

    def __init__(self, separator, film: str, start: str) -> None:
        self.film = film
        self._start = start
        self._folder = os.path.dirname(start)
        self._made_with = _settings(separator)
        self._unit = next(iter(separator.onnx_execution_provider), "CPU").removesuffix("ExecutionProvider")
        self._keeps = True
        self._taken: list[str] = []
        self._units: Counter = Counter()
        self._earlier: dict[str, str] = {}
        self._make_folder()
        for name in self._usable():
            with contextlib.suppress(OSError):  # a piece that can't be read is made again
                self._add(name)

    def _make_folder(self) -> None:
        try:
            os.mkdir(self._folder)
        except FileExistsError:
            pass
        except OSError as exc:
            self._keep_none(exc)

    def _keep_none(self, why: OSError) -> None:
        """From here on. When the request has ended and removed its folder, nothing is wrong."""
        self._keeps = False
        if os.path.isdir(os.path.dirname(self._folder)):
            logger.warning("[UVR] This film's finished pieces can't be kept, so a new start isolates it from the front: %s", why)

    def _usable(self) -> list[str]:
        """The earlier starts' pieces that can be taken. The others are deleted.

        Nobody checks a voice for being bad. After a failure the last one is deleted too, as it was made just before.
        """
        names = self._all()
        candidates = names if self._forget_no_failure() else names[:-1]
        usable = [name for name in candidates if name.split("-")[2] == self._made_with]
        for name in {_UNFINISHED, *names}.difference(usable):
            shutil.rmtree(os.path.join(self._folder, name), ignore_errors=True)
        return usable

    def _all(self) -> list[str]:
        """Every start's pieces, in the order they were made."""
        return _all_in(self._folder)

    def _add(self, name: str) -> None:
        """Know a piece by its sound's checksum. The sound itself is deleted, before the film is cut again."""
        path, checksum = os.path.join(self._folder, name), name.split("-")[4]
        if not checksum:
            checksum = _checksum(os.path.join(path, _SOUND))
            os.rename(path, path + checksum)
            path += checksum
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(path, _SOUND))
        self._earlier[checksum] = path

    def take(self, sound: str) -> list[str] | None:
        """The names of this sound's voice, now next to it, or None when it has to be made."""
        if not self._earlier:
            return None
        try:
            piece = self._earlier.get(_checksum(sound))
            return self._put_next_to(sound, piece) if piece else None
        except OSError as exc:
            logger.warning("[UVR] A finished piece can't be used and is isolated again: %s", exc)
            return None

    def _put_next_to(self, sound: str, piece: str) -> list[str]:
        stem = os.path.splitext(sound)[0]
        voices = {name: stem + name.removeprefix(_VOICE) for name in _names(piece)}
        for name, voice in voices.items():
            os.link(os.path.join(piece, name), voice)
        self._taken.append(os.path.basename(stem))
        self._units[os.path.basename(piece).split("-")[3]] += 1
        return [os.path.basename(voice) for voice in voices.values()]

    def keep(self, sound: str, voices: list[str]) -> list[str]:
        """Put a finished piece aside, whole or not at all. Gives ``voices`` back."""
        self._units[self._unit] += 1
        if self._keeps and voices:
            unfinished = os.path.join(self._folder, _UNFINISHED)
            try:
                self._link(sound, voices, unfinished)
                os.rename(unfinished, f"{self._start}{self._next_number():04d}-{self._made_with}-{self._unit}-")
            except OSError as exc:
                shutil.rmtree(unfinished, ignore_errors=True)
                self._keep_none(exc)
        return voices

    @staticmethod
    def _link(sound: str, voices: list[str], folder: str) -> None:
        """The library names a voice after its sound. What it adds to that name is kept, as the sound has another name next time."""
        os.mkdir(folder)
        os.link(sound, os.path.join(folder, _SOUND))
        stem = os.path.splitext(sound)[0]
        for voice in voices:
            path = os.path.join(os.path.dirname(sound), voice)
            os.link(path, os.path.join(folder, _VOICE + path.removeprefix(stem)))

    def _next_number(self) -> int:
        """After the highest of all, so that the last name is the last one made."""
        return max((int(name.split("-")[1]) for name in self._all()), default=0) + 1

    def no_failure_in(self, yield_cb):
        """``yield_cb``, where a start can end by a pause or a cancel. It lets go of the lock, so the mark is there before."""

        def marked():
            self.mark_no_failure()
            yield_cb()
            self._forget_no_failure()

        return yield_cb and marked

    def mark_no_failure(self) -> None:
        """This start ends well, if it ends here."""
        with contextlib.suppress(OSError), open(os.path.join(self._folder, _NO_FAILURE), "wb"):
            pass

    def _forget_no_failure(self) -> bool:
        """Whether the mark was there."""
        try:
            os.remove(os.path.join(self._folder, _NO_FAILURE))
        except OSError:
            return False
        return True

    def tell_taken(self) -> int:
        """Say which pieces weren't isolated again, and give their number."""
        if self._taken:
            logger.info("[UVR] Finished before and not isolated again: %s", ", ".join(self._taken))
        return len(self._taken)

    def tell_units(self, job) -> None:
        """Say so when the voice isn't from one unit.

        A start that goes to the processor tells the job itself. One that took such pieces has to do it here: the job forgot of
        them when it started again (stems.clear_cpu_fallback), as nobody knows by then which pieces will be taken.
        """
        if self._unit != "CPU" and self._units["CPU"]:
            job.update_task_metadata(isolation="cpu", isolation_cpu_reason="the card failed before the isolation was interrupted")
        if len(self._units) > 1:
            made = " and ".join(f"{count} from {unit}" for unit, count in self._units.items())
            logger.info("[UVR] The pieces of this film's voice come from two units: %s", made)


def _all_in(folder: str) -> list[str]:
    """The finished pieces there, without a half one and the mark."""
    return [name for name in _names(folder) if "-" in name]


def _names(folder: str) -> list[str]:
    try:
        return sorted(os.listdir(folder))
    except OSError:
        return []


def _checksum(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _settings(separator) -> str:
    """What a voice depends on beside the sound and the unit, as one short name."""
    model = os.path.join(config.UVR_MODEL_DIR, config.VOCAL_SEPARATION_MODEL)
    of_separator = ("arch_specific_params", "normalization_threshold", "amplification_threshold", "sample_rate")
    known: list = [config.VOCAL_SEPARATION_MODEL, config.UVR_CHUNK_DURATION, *(getattr(separator, name, None) for name in of_separator)]
    with contextlib.suppress(OSError):
        known += [os.stat(model).st_size, os.stat(model).st_mtime_ns]
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        known.append(importlib.metadata.version("audio-separator"))
    return hashlib.sha256(repr(known).encode()).hexdigest()[:16]
