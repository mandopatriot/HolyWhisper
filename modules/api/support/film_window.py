"""Cuts the window a request asks for (path_window) out of a library file, into a WAV the routes take as an upload.

So the centre channel, vocal isolation, language detection and every engine need nothing of their own for a
window, and a job's length and times are the window's.

The cut is made before the job exists, on a thread that can be left behind: nothing stops a read from a network
folder that hangs.
"""

import contextvars
import json
import logging
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import PurePosixPath
from typing import Optional

import anyio
from fastapi import Response
from fastapi.responses import JSONResponse

from modules.api.support import path_window, source_resolution
from modules.api.support import request_utils as routes_utils
from modules.api.support.client_errors import ClientError
from modules.api.support.local_path import is_path_approved
from modules.api.support.path_window import PathWindow
from modules.core import config, process_exec, utils

logger = logging.getLogger(__name__)

#: Reading the film may take this long, and so may every 5% of the cut.
_PATIENCE_SEC = 30.0
#: Cuts at the same moment. There are more threads, as some can be stuck in a folder that hangs.
_AT_ONCE = anyio.CapacityLimiter(4)
_THREADS = ThreadPoolExecutor(12, "film-window")
#: The folders a read still hangs in, with the reason their windows are refused for.
_HANGING: dict[str, str] = {}

_FACTS = "stream=index,codec_type,channel_layout:format=duration,size"

#: The decode starts this much earlier: near the place ffmpeg jumps to, sound can be missing, and some codecs need a run-up.
_RUN_UP_MS = 5000

#: Two graphs, because ffmpeg rebuilds the first one when a track changes between stereo and surround on the way.
#: The second one counts the time, so it has to live on: it fills a late start and every hole with silence, and
#: drops what comes before the window. ffmpeg's own default leaves holes of up to 100 ms. It never hears of the
#: track's end, so the silence after that has to come from the first.
_TRACK_GRAPH = "[0:{index}]aformat=sample_rates=48000:channel_layouts={layout},apad[track]"
_CLOCK_GRAPH = "[track]aresample=48000:async=1:min_hard_comp=0.02:first_pts={first},asetpts=N/SR/TB[window]"


class WindowCut(routes_utils.MaterializedUploadPath):
    """The cut's path. ``original_filename`` is the film's name, and ``answer`` what the client is told about the window."""

    answer: dict


@dataclass
class _Pulse:
    """Tells the waiting request that its cut still gets on and where it is, and the cut that nobody waits for it any more."""

    last: float = field(default_factory=time.monotonic)
    over: bool = False
    place: str = ""

    def beat(self) -> None:
        """The cut has got further."""
        if self.over:
            raise RuntimeError("nobody waits for this window any more")
        self.last = time.monotonic()


async def resolve_source(local_path, audio_file, file, form_data, request) -> tuple:
    """What resolve_and_materialize_upload gives. For a window that's its cut or a refusal, never the upload or ``video_file``."""
    wanted = path_window.from_query(request.query_params)
    if wanted is None:
        return await routes_utils.resolve_and_materialize_upload(local_path, audio_file, file, form_data, request)
    source = await _cut_or_give_up(request.query_params["local_path"], wanted)
    utils.THREAD_CONTEXT.audio_source_mode = f"Audio source: WINDOW {source.answer} of {source.original_filename}"
    return None, source


def finish_answer(source, answer: Response) -> Response:
    """The route's answer. One for a window says which, in X-Window and in a JSON body; any other stays as it is."""
    if not isinstance(source, WindowCut) or answer.status_code != 200:
        return answer
    if isinstance(answer, JSONResponse):
        answer = JSONResponse(json.loads(answer.body) | {"window": source.answer})
    answer.headers["X-Window"] = json.dumps(source.answer)
    return answer


def subtitle_path(source, path: Optional[str]) -> Optional[str]:
    """The path a subtitle is named after: the film's for a window, whose own is a temporary file."""
    return source.original_filename if isinstance(source, WindowCut) else path


async def _cut_or_give_up(local_path: str, wanted: PathWindow) -> WindowCut:
    """The cut, or a refusal once it hasn't got further for ``_PATIENCE_SEC``. It doesn't wait for a thread or process that hangs."""
    folder = os.path.dirname(local_path)
    async with _AT_ONCE:
        if folder in _HANGING:
            raise _unreadable(_HANGING[folder])
        pulse = _Pulse()
        job = _THREADS.submit(contextvars.copy_context().run, cut, local_path, wanted, pulse)
        try:
            while not job.done():
                if time.monotonic() - pulse.last > _PATIENCE_SEC:
                    logger.warning("[Window] The film's folder hasn't answered for %.0f s; the window is refused.", _PATIENCE_SEC)
                    # Told for the approved folders only, so the answer says nothing about any other.
                    approved = is_path_approved(pulse.place, config.APPROVED_ROOTS)
                    _HANGING[folder] = reason = "folder_not_answering" if approved else "not_readable"
                    job.add_done_callback(lambda _: _HANGING.pop(folder, None))
                    raise _unreadable(reason)
                await anyio.sleep(0.05)
        finally:
            pulse.over = True
        return job.result()


def _unreadable(reason: str = "not_readable") -> ClientError:
    """The refusal for a film that is missing, not allowed or no film: always the same, so it doesn't tell which."""
    return ClientError("The film can't be read.", 404, reason)


def cut(local_path: str, wanted: PathWindow, pulse: Optional[_Pulse] = None) -> WindowCut:
    """The wanted window of the film as a WAV of exactly that length, with an end past the film's moved back to it."""
    pulse, local_path = pulse or _Pulse(), local_path.strip().strip('"').strip("'")
    _follow(local_path, pulse)
    film, facts = _open(local_path)
    track = _track(facts, wanted.audio_stream)
    window = wanted.cut_to(_film_end_ms(film, facts, wanted))
    seek_ms = _seek_ms(film, window.start_ms)
    seek = ["-ss", f"{seek_ms / 1000:.3f}"] if seek_ms else []
    track_graph = _TRACK_GRAPH.format(index=track["index"], layout=_layout(film, track, window))
    clock_graph = _CLOCK_GRAPH.format(first=(window.start_ms - seek_ms) * 48)
    wav = utils.cut_to_wav(
        film,
        (window.end_ms - window.start_ms) / 1000,
        # Without -seek_timestamp, ffmpeg counts from the file's first timestamp instead of from zero.
        input_flags=["-seek_timestamp", "1", *seek],
        output_flags=["-filter_complex", track_graph, "-filter_complex", clock_graph, "-map", "[window]"],
        yield_cb=pulse.beat,  # when ffmpeg starts, and after every 5%
    )
    if not wav:
        raise ClientError("FFmpeg conversion failed - invalid media format")
    result = WindowCut(wav)
    result.original_filename = os.path.basename(local_path)
    result.answer = {**vars(window), "file_size": int(facts["format"]["size"])}
    return result


def _follow(local_path: str, pulse: _Pulse) -> None:
    """Go to the film link by link, as the folder check does, and note each place before touching it: that's where a hang is."""
    place, rest, links = "/", list(PurePosixPath(local_path).parts), 0
    while rest and links < 40:
        place = pulse.place = os.path.normpath(os.path.join(place, rest.pop(0)))
        if os.path.islink(place):
            place, rest, links = os.path.dirname(place), [*PurePosixPath(os.readlink(place)).parts, *rest], links + 1


def _open(local_path: str) -> tuple[str, dict]:
    """The film's real path and what ffprobe says about it."""
    film = "\0" not in local_path and source_resolution.resolve_local_path(local_path)
    if film and os.path.isfile(film):
        found = _probe(film, "-show_entries", _FACTS, "-of", "json")
        if found:
            return film, json.loads(found)
    raise _unreadable()


def _probe(film: str, *arguments: str) -> str:
    """ffprobe's answer, empty when it can't read the film."""
    try:
        result = process_exec.run_capture(["ffprobe", "-v", "error", *arguments, film], timeout=_PATIENCE_SEC)
    except process_exec.CommandTimeoutError as exc:
        raise _unreadable("folder_not_answering") from exc
    return result.stdout if result.returncode == 0 else ""


def _track(facts: dict, audio_stream: int) -> dict:
    """What ffprobe says about the wanted track. ``audio_stream`` counts audio tracks only."""
    tracks = [stream for stream in facts["streams"] if stream.get("codec_type") == "audio"]
    if audio_stream >= len(tracks):
        raise ClientError(f"The film has no audio track {audio_stream}.", 422)
    return tracks[audio_stream]


def _film_end_ms(film: str, facts: dict, wanted: PathWindow) -> int:
    """Where the film ends, rounded up: a client that knows the length rounded down refuses an earlier end.

    That's the length in the header, as the client reads it. Some files count it from their first timestamp
    instead of from zero, so for a window past it the last packets are read too, and the later end counts.
    """
    header_ms = _whole_ms(facts["format"].get("duration", "0"))
    if wanted.end_ms <= header_ms:
        return header_ms
    first, last = max(wanted.start_ms, header_ms - 10_000) / 1000, wanted.end_ms / 1000 + 10
    packets = _probe(film, "-read_intervals", f"{first}%{last}", "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0")
    return max([header_ms, *(_whole_ms(*re.findall(r"[0-9.]+", packet)[:2]) for packet in packets.splitlines())])


def _whole_ms(*seconds: str) -> int:
    """The sum in whole milliseconds, rounded up."""
    return math.ceil(sum(map(Decimal, seconds)) * 1000)


def _seek_ms(film: str, start_ms: int) -> int:
    """Where ffmpeg jumps to before it decodes. It jumps to a picture, and past the place when the film's first one is later.

    Then the decode begins with the file, as sound before the picture would be lost.
    """
    place_ms = max(0, start_ms - _RUN_UP_MS)
    packet = _probe(film, "-read_intervals", f"{place_ms / 1000}%+#1", "-show_entries", "packet=pts_time,dts_time", "-of", "csv=p=0")
    landed = [float(seconds) * 1000 for seconds in re.findall(r"[0-9.]+", packet)]
    return place_ms if landed and min(landed) <= place_ms else 0


def _layout(film: str, track: dict, window: PathWindow) -> str:
    """The track's channels at the window's start, as they can change on the way."""
    first, last = max(0, window.start_ms - 1000) / 1000, window.start_ms / 1000 + 1
    place = ["-select_streams", f"a:{window.audio_stream}", "-read_intervals", f"{first}%{last}"]
    found = _probe(film, *place, "-show_entries", "frame=channel_layout", "-of", "csv=p=0").replace(",", "").split("\n")
    return [layout for layout in ("stereo", track.get("channel_layout"), *found) if layout and layout != "unknown"][-1]
