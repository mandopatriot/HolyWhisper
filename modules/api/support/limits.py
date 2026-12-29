"""What a request may bring: an upload that fits the limit and the disk, 1 MB of text, and audio that isn't endless.

Each refusal names the limit and the way out. It's logged as a warning too: Bazarr doesn't show the server's text, and a
client that is still sending may only see a broken connection.
"""

import logging
import math
import shutil
import tempfile
from collections.abc import Callable, Iterable
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from modules.api.support.client_errors import ClientError
from modules.core import config_limits

logger = logging.getLogger(__name__)

GB = 1_000_000_000
#: All the text of one request, a JSON body or the fields of a form. The longest prompt a model reads is about 1 KB.
MAX_TEXT_BYTES = 1_000_000
#: A file up to this size stays in memory as it arrives (Starlette's spool_max_size).
_IN_MEMORY = 1024 * 1024
#: FastAPI's own limits for one form, so its text can't fill the memory before it's added up.
FORM_LIMITS: dict[str, Any] = {"max_files": 10, "max_fields": 100, "max_part_size": MAX_TEXT_BYTES}
TOO_MUCH_TEXT = (
    "The text of this request is over the server's limit of 1 MB. Only a file may be larger, sent as a form's audio_file with a file name."
)
_WAY_OUT = "Let the server read the file itself with local_path, or raise MAX_UPLOAD_GB."


class TooMuch(HTTPException):
    """A body that is refused before the route has it."""

    def __init__(self, message: str, status_code: int = 413, reason: str = "too_large"):
        super().__init__(status_code, message)
        self.reason = reason

    def answer(self) -> JSONResponse:
        """As the routes answer their own errors. The rest of the body isn't read, so the connection ends."""
        logger.warning("[Limits] Refused with %d: %s", self.status_code, self.detail)
        return JSONResponse({"error": self.detail, "reason": self.reason}, self.status_code, headers={"Connection": "close"})


def _gb(size: float, rounded: Callable[[float], int]) -> str:
    """At most one decimal, and none that is 0. Rounded so that a size over another one never looks the same."""
    unit, name = (GB, "GB") if size >= GB / 10 else (1_000_000, "MB")
    return f"{rounded(size / unit * 10) / 10:g} {name}"


def _room() -> Optional[int]:
    """The largest upload that can be saved as it arrives, or None when the disk doesn't tell.

    A copy into our own folders comes later, and only when the sound isn't read by its path. It has its own answer.
    """
    try:
        disk = shutil.disk_usage(tempfile.gettempdir())
    except OSError:
        return None
    return disk.free if disk.total else None


def _check_announced(size: int, is_upload: bool) -> None:
    """A body whose size is known before it's read."""
    if is_upload:
        _check_upload(size)
    elif size > MAX_TEXT_BYTES:
        raise TooMuch(TOO_MUCH_TEXT)


def _check_upload(size: int) -> None:
    if 0 < config_limits.MAX_UPLOAD_GB * GB < size:
        raise TooMuch(_too_large())
    room = _room() if size > _IN_MEMORY else None
    if room is not None and size > room:
        text = f"The server's disk has no room for this upload of {_gb(size, math.ceil)}."
        raise TooMuch(f"{text} The largest that fits now is {_gb(room, math.floor)}.", 507, "no_disk_space")


def _too_large() -> str:
    return f"This upload is over the server's limit of {config_limits.MAX_UPLOAD_GB:g} GB. {_WAY_OUT}"


def _limited(app: ASGIApp) -> ASGIApp:
    """``app`` that refuses a body too large at once when it says its size, and otherwise as soon as it has sent too much."""

    async def _app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        is_upload = headers.get("content-type", "").lower().startswith("multipart/")
        size = headers.get("content-length", "")
        try:
            _check_announced(int(size) if size.isdecimal() else 0, is_upload)
        except TooMuch as error:
            await error.answer()(scope, receive, send)
            return
        await app(scope, _counted(receive, is_upload), send)

    return _app


def _counted(receive: Receive, is_upload: bool) -> Receive:
    """``receive`` that stops a body that didn't say its size, or a wrong one."""
    most, seen = config_limits.MAX_UPLOAD_GB * GB if is_upload else MAX_TEXT_BYTES, 0

    async def _receive() -> Message:
        nonlocal seen
        message = await receive()
        seen += len(message.get("body", b""))
        if 0 < most < seen:
            raise TooMuch(_too_large() if is_upload else TOO_MUCH_TEXT)
        return message

    return _receive


def add_to(app: FastAPI) -> None:
    """Put the limits right in front of the routes, behind the checks of the key and the page."""
    app.add_middleware(_limited)

    @app.exception_handler(TooMuch)
    async def _answer(_request: Request, error: TooMuch) -> JSONResponse:
        return error.answer()


def is_long_field(error: HTTPException) -> bool:
    """Whether the web framework gave up on a form because one text field alone is over the limit."""
    return error.status_code == 400 and str(error.detail).startswith("Part exceeded maximum size")


def check_text(fields: Iterable[tuple[str, Any]]) -> None:
    """All the text fields of a form together, also those of the same name. Its files don't count."""
    if sum(len(value.encode(errors="surrogatepass")) for _, value in fields if isinstance(value, str)) > MAX_TEXT_BYTES:
        raise ClientError(TOO_MUCH_TEXT, 413, "too_large")


def check_length(seconds: Optional[float]) -> None:
    """The length of the converted sound. The length a file says it has can be far off, so it decides nothing."""
    most = config_limits.MAX_AUDIO_HOURS
    if 0 < most * 3600 < (seconds or 0):
        text = f"This audio is longer than the server's limit of {most:g} hour{'' if most == 1 else 's'}."
        raise ClientError(f"{text} Split the file, or raise MAX_AUDIO_HOURS.", 413, "too_large")
