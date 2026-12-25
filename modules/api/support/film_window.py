"""Cuts the window a request asks for (path_window) out of a library file, into a WAV the routes take as an upload.

So the centre channel, vocal isolation, language detection and every engine need nothing of their own for a
window, and a job's length and times are the window's.

The path goes through the folder check of all path requests. The cut is made before the job exists, on a thread
that can be left behind: nothing stops a read from a network folder that hangs.
"""

import collections
import contextvars
import functools
import json
import logging
import math
import os
import re
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Callable, Optional

import anyio
from fastapi import Response
from fastapi.responses import JSONResponse

from modules.api.support import path_window, request_utils, source_resolution
from modules.api.support.client_errors import ClientError
from modules.api.support.local_path import Way, approved_folder, ask_folder
from modules.api.support.path_window import PathWindow
from modules.api.support.readable_json import ReadableJSONResponse
from modules.core import config, process_exec, source_read, utils, utils_helpers
from modules.inference.scheduler import abandoned

logger = logging.getLogger(__name__)

#: Reading the film may take this long, as in the folder check, for each ffprobe, and for the cut without getting further.
_PATIENCE_SEC = 30.0
#: Cuts at the same moment.
_AT_ONCE = anyio.CapacityLimiter(4)
#: Each approved folder has threads of its own, so cuts stuck in one that hangs take none from the others.
_THREADS: dict[str, ThreadPoolExecutor] = collections.defaultdict(lambda: ThreadPoolExecutor(4, "film-window"))

#: What the folder is to blame for: a read error, or a cut that got on but took far too long, as from a slow cloud drive.
_FOLDER_FAILS = (utils_helpers.SourceReadError, process_exec.CommandTimeoutError)

#: The decode starts this much earlier: near the place ffmpeg jumps to, sound can be missing, and some codecs need a run-up.
_RUN_UP_MS = 5000

#: Two graphs, because ffmpeg rebuilds the first one when a track changes between stereo and surround on the way.
#: The second one counts the time, so it has to live on: it fills a late start and every hole with silence, and
#: drops what comes before the window. ffmpeg's own default leaves holes of up to 100 ms. It never hears of the
#: track's end, so the silence after that has to come from the first.
_TRACK_GRAPH = "[0:{index}]aformat=sample_rates=48000:channel_layouts={layout},apad[track]"
_CLOCK_GRAPH = "[track]aresample=48000:async=1:min_hard_comp=0.02:first_pts={first},asetpts=N/SR/TB[window]"


class WindowCut(request_utils.MaterializedUploadPath):
    """The cut's path. ``original_filename`` is the name the client asked for, and ``answer`` what it's told about the window."""

    answer: dict


@dataclass(eq=False)
class _Read(Way):
    """One window's film being read: in which approved folder, where it is, whether it gets on, and whether anybody still waits for it."""

    folder: str
    place: str
    last: float = field(default_factory=time.monotonic)
    over: bool = False

    def beat(self) -> None:
        """The read has got further."""
        if self.over:
            raise RuntimeError("nobody waits for this window any more")
        self.last = time.monotonic()

    def goes_to(self, place: str) -> None:
        """The next step asks the folder of ``place``, unless another read hangs in there."""
        self.folder, self.place, self.last = approved_folder(place), place, time.monotonic()
        _refuse_if_hanging(self.folder)

    def run(self, step: Callable, *args):
        """``step`` on a thread of the folder, listed in ``_READS`` until it returns, however long that takes."""
        _READS.append(self)
        try:
            return step(*args)
        finally:
            _READS.remove(self)


#: The reads at work now. One that hangs stays here after its window was refused.
_READS: list[_Read] = []


async def resolve_source(local_path, audio_file, file, form_data, request) -> tuple:
    """What resolve_and_materialize_upload gives. For a window that's its cut or a refusal, never the upload or ``video_file``."""
    wanted = path_window.from_query(request.query_params)
    if wanted is None:
        return await request_utils.resolve_and_materialize_upload(local_path, audio_file, file, form_data, request)
    source = await _cut_or_give_up(request, wanted)
    utils.THREAD_CONTEXT.audio_source_mode = f"Audio source: WINDOW {source.answer} of {source.original_filename}"
    return None, source


def finish_answer(source, answer: Response | dict) -> Response | dict:
    """The route's answer. One for a window says which, in X-Window and in a JSON body; any other stays as it is."""
    if not isinstance(source, WindowCut):
        return answer
    answer = ReadableJSONResponse(answer) if isinstance(answer, dict) else answer
    if answer.status_code != 200:
        return answer
    if isinstance(answer, JSONResponse):
        answer = JSONResponse(json.loads(answer.body) | {"window": source.answer})
    answer.headers["X-Window"] = json.dumps(source.answer)
    return answer


def subtitle_path(source, path: Optional[str]) -> Optional[str]:
    """The path a subtitle is named after: the film's for a window, whose own is a temporary file."""
    return source.original_filename if isinstance(source, WindowCut) else path


async def _cut_or_give_up(request, wanted: PathWindow) -> WindowCut:
    """The cut, or a refusal once it hasn't got further for ``_PATIENCE_SEC``. It doesn't wait for a thread or process that hangs."""
    path = request.query_params["local_path"].strip().strip('"').strip("'")
    read = _Read(approved_folder(path), path)
    film = await _find(read, path)
    # Links can lead to another approved folder. When that one is a link itself, only the path's own name tells the folder.
    read.folder = read.place = approved_folder(film) or approved_folder(path)
    async with _AT_ONCE, abandoned.watching(request) as gone:
        _refuse_if_hanging(read.folder)
        read.beat()
        job = _THREADS[read.folder].submit(contextvars.copy_context().run, read.run, cut, film, wanted, read)
        try:
            while not job.done():
                if time.monotonic() - read.last > _PATIENCE_SEC:
                    raise _not_answering(read)
                if gone.is_set():
                    raise ClientError(*abandoned.error())
                await anyio.sleep(0.05)
        finally:
            read.over = True
    result = _result(job, read)
    result.original_filename = os.path.basename(path)
    return result


def _result(job: Future, read: _Read) -> WindowCut:
    """The cut. A read error before it began is the folder's, as one on the way is."""
    try:
        return job.result()
    except utils_helpers.SourceReadError as exc:
        raise _not_answering(read) from exc


async def _find(read: _Read, path: str) -> str:
    """The film's real path, from the folder check of all path requests."""
    try:
        film = await ask_folder(_resolve, path, None, read)
    except utils_helpers.SourceReadError as exc:
        _refuse_if_hanging(read.folder)
        raise _not_answering(read) from exc
    if not film:
        raise _unreadable()
    return film


def _resolve(path: str) -> Optional[str]:
    """The folder check itself. A film it doesn't find may be in a folder that gives read errors."""
    if "\0" in path or len(path) > request_utils.LONGEST_PATH:  # no film's, and asking for it raises or fills the log
        return None
    film = source_resolution.resolve_local_path(path)
    if not film and approved_folder(path):
        source_read.stop_if_folder_fails(path.strip().strip('"').strip("'"))
    return film


def _refuse_if_hanging(folder: str) -> None:
    """Refuse a window at once while another read still hangs in its folder."""
    for read in tuple(_READS):
        if read.folder == folder and time.monotonic() - read.last > _PATIENCE_SEC:
            raise _not_answering(read)


def _not_answering(read: _Read) -> ClientError:
    """The refusal for a folder that hangs. Only an approved one is called that, so the answer says nothing about any other."""
    logger.warning("[Window] The film's folder doesn't answer; the window is refused.")
    return _unreadable("folder_not_answering" if approved_folder(read.place) else "not_readable")


def _unreadable(reason: str = "not_readable") -> ClientError:
    """The refusal for a film that is missing, not allowed or no film: always the same, so it doesn't tell which."""
    return ClientError("The film can't be read.", 404, reason)


def cut(film: str, wanted: PathWindow, read: Optional[_Read] = None) -> WindowCut:
    """The wanted window of the film as a WAV of exactly that length, with an end past the film's moved back to it."""
    read, before = read or _Read("", film), _look(film)
    probe = functools.partial(_probe, film, read)
    facts = json.loads(probe("-show_entries", "stream=index,codec_type,channel_layout:format=duration", "-of", "json") or "{}")
    track = _track(facts, wanted.audio_stream)
    window = wanted.cut_to(_film_end_ms(probe, facts, wanted))
    seek_ms = _seek_ms(probe, window.start_ms)
    seek = ["-ss", f"{seek_ms / 1000:.3f}"] if seek_ms else []
    track_graph = _TRACK_GRAPH.format(index=track["index"], layout=_layout(probe, track, window))
    clock_graph = _CLOCK_GRAPH.format(first=window.start_ms * 48)
    # Without -seek_timestamp, ffmpeg counts from the file's first timestamp instead of from zero. Without -copyts it takes the
    # clock of a recording or a Blu-ray's .m2ts, which starts minutes or hours in, for a jump and moves it. With it, an accurate
    # seek would add that start once more and cut the window away. The clock graph drops what comes before the window anyway.
    source = ["-seek_timestamp", "1", "-copyts", "-noaccurate_seek", *seek, "-i", film]
    graphs = ["-filter_complex", track_graph, "-filter_complex", clock_graph, "-map", "[window]"]
    result = WindowCut(_to_wav([*source, *graphs], (window.end_ms - window.start_ms) / 1000, read))
    if _look(film) != before:
        raise _unreadable()
    result.answer = {**vars(window), "file_size": before[0]}
    return result


def _look(film: str) -> tuple[int, int]:
    """The film's size and time, to tell it from another file put in its place. Not its inode, as some network folders change that."""
    found = os.path.realpath(film) == film and os.path.isfile(film) and os.stat(film)
    if not found:
        source_read.stop_if_folder_fails(film)
        raise _unreadable()
    return found.st_size, found.st_mtime_ns


def _to_wav(arguments: list[str], seconds: float, read: _Read) -> str:
    """The WAV in the temp folder, or on persistent storage when that is full, as for a whole film."""
    # Room for eight channels, the most a film's track has.
    folder = config.get_temp_dir(required_bytes=int(seconds * 48000 * 2 * 8))
    try:
        return _cut_into(folder, arguments, seconds, read)
    except utils_helpers.NoTempSpaceError:
        if folder == config.PERSISTENT_TEMP_DIR:
            raise
    logger.warning("[Window] The temp folder ran out of space; cutting again on persistent storage (disk fallback).")
    return _cut_into(config.PERSISTENT_TEMP_DIR, arguments, seconds, read)


def _cut_into(folder: str, arguments: list[str], seconds: float, read: _Read) -> str:
    """ffmpeg's WAV of that length in ``folder``. A failure leaves no file."""
    threads, places, full = str(config.FFMPEG_THREADS), set(), []
    command = ["ffmpeg", "-y", "-loglevel", "error", "-progress", "pipe:1", "-threads", threads, "-filter_threads", threads]
    command += ["-err_detect", "ignore_err", "-fflags", "+genpts+discardcorrupt", *arguments, "-c:a", "pcm_s16le", "-t", f"{seconds:.3f}"]

    def _on_line(line: str) -> None:
        utils_helpers.stop_on_read_error(line)
        if line.rstrip().endswith(process_exec.FULL):
            full.append(line)
        if line.startswith("out_time_ms=") and line not in places:  # ffmpeg names the same place again and again while it hangs
            places.add(line)
            read.beat()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=folder) as file:
        wav = utils.track_file(file.name)
    try:
        process_exec.run_stream([*command, wav], max(300.0, seconds * 5), _on_line)
        read.beat()
        return wav
    except RuntimeError as exc:
        Path(wav).unlink(missing_ok=True)
        if isinstance(exc, _FOLDER_FAILS):  # the rest of the window would be silence
            raise _unreadable("folder_not_answering") from exc
        if full:  # a later try can work, so the film isn't blamed
            raise utils_helpers.NoTempSpaceError(full[0]) from exc
        raise ClientError("FFmpeg conversion failed - invalid media format") from exc


def _probe(film: str, read: _Read, *arguments: str) -> str:
    """ffprobe's answer, empty when it can't read the film."""
    try:
        result = process_exec.run_capture(["ffprobe", "-v", "error", *arguments, film], timeout=_PATIENCE_SEC)
    except process_exec.CommandTimeoutError as exc:
        raise _unreadable("folder_not_answering") from exc
    read.beat()
    if result.returncode != 0:
        source_read.stop_if_folder_failed(result.stderr, film)
    return result.stdout if result.returncode == 0 else ""


def _track(facts: dict, audio_stream: int) -> dict:
    """What ffprobe says about the wanted track. ``audio_stream`` counts audio tracks only."""
    if not facts:
        raise _unreadable()
    tracks = [stream for stream in facts["streams"] if stream.get("codec_type") == "audio"]
    if audio_stream >= len(tracks):
        raise ClientError(f"The film has no audio track {audio_stream}.", 422)
    return tracks[audio_stream]


def _film_end_ms(probe: Callable[..., str], facts: dict, wanted: PathWindow) -> int:
    """Where the film ends, rounded up: a client that knows the length rounded down refuses an earlier end.

    That's the length in the header, as the client reads it. Some files count it from their first timestamp
    instead of from zero, so for a window past it the last packets are read too, and the later end counts.
    """
    header_ms = _whole_ms(facts["format"].get("duration", "0"))
    if wanted.end_ms <= header_ms:
        return header_ms
    first, last = max(wanted.start_ms, header_ms - 10_000) / 1000, wanted.end_ms / 1000 + 10
    packets = probe("-read_intervals", f"{first}%{last}", "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0")
    return max([header_ms, *(_whole_ms(*re.findall(r"[0-9.]+", packet)[:2]) for packet in packets.splitlines())])


def _whole_ms(*seconds: str) -> int:
    """The sum in whole milliseconds, rounded up."""
    return math.ceil(sum(map(Decimal, seconds)) * 1000)


def _seek_ms(probe: Callable[..., str], start_ms: int) -> int:
    """Where ffmpeg jumps to before it decodes. It jumps to a picture, and past the place when the film's first one is later.

    Then the decode begins with the file, as sound before the picture would be lost.
    """
    place_ms = max(0, start_ms - _RUN_UP_MS)
    packet = probe("-read_intervals", f"{place_ms / 1000}%+#1", "-show_entries", "packet=pts_time,dts_time", "-of", "csv=p=0")
    landed = [float(seconds) * 1000 for seconds in re.findall(r"[0-9.]+", packet)]
    return place_ms if landed and min(landed) <= place_ms else 0


def _layout(probe: Callable[..., str], track: dict, window: PathWindow) -> str:
    """The track's channels at the window's start, as they can change on the way."""
    first, last = max(0, window.start_ms - 1000) / 1000, window.start_ms / 1000 + 1
    place = ["-select_streams", f"a:{window.audio_stream}", "-read_intervals", f"{first}%{last}"]
    found = probe(*place, "-show_entries", "frame=channel_layout", "-of", "csv=p=0").replace(",", "").split("\n")
    return [layout for layout in ("stereo", track.get("channel_layout"), *found) if layout and layout != "unknown"][-1]
