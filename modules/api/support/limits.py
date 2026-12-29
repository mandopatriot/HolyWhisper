"""What a request may bring: an upload that fits the limit and the disk, 1 MB of text, and audio that isn't endless.

Each refusal names the limit and the way out. It's logged as a warning too: Bazarr doesn't show the server's text, and a
client that is still sending may only see a broken connection.
"""

import logging
import os
import shutil
import tempfile
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from modules.api.support.client_errors import ClientError
from modules.core import config, config_limits

logger = logging.getLogger(__name__)

GB = 1_000_000_000
#: All the text of one request, a JSON body or the fields of a form. The longest prompt a model reads is about 1 KB.
MAX_TEXT_BYTES = 1_000_000
#: FastAPI's own limits for one form, so its text can't fill the memory before it's added up.
FORM_LIMITS: dict[str, Any] = {"max_files": 10, "max_fields": 100, "max_part_size": MAX_TEXT_BYTES}
TOO_MUCH_TEXT = "The text of this request is over the server's limit of 1 MB. Only a file may be larger, sent as a form's audio_file."
_WAY_OUT = "Let the server read the file itself with local_path, or raise MAX_UPLOAD_GB."


class TooMuch(HTTPException):
    """A body that is refused before the route has it."""

    def __init__(self, message: str, status_code: int = 413, reason: str = "too_large"):
        super().__init__(status_code, message)
        self.reason = reason
        logger.warning("[Limits] Refused with %d: %s", status_code, message)

    def answer(self) -> JSONResponse:
        """As the routes answer their own errors. The rest of the body isn't read, so the connection ends."""
        return JSONResponse({"error": self.detail, "reason": self.reason}, self.status_code, headers={"Connection": "close"})


def _number(value: float) -> str:
    """At most one decimal, and none that is 0."""
    return f"{value:.1f}".removesuffix(".0")


def _gb(size: float) -> str:
    return f"{_number(size / GB)} GB" if size >= GB / 10 else f"{_number(size / 1_000_000)} MB"


def _free(folder: str) -> tuple[int, int]:
    """(the disk, its free bytes)."""
    return os.stat(folder).st_dev, shutil.disk_usage(folder).free


def _room() -> Optional[int]:
    """The largest upload that can be saved, or None when it can't be told.

    It's written twice: by the web framework as it arrives, then into the first of our folders that has room.
    """
    try:
        first, *ours = [_free(folder) for folder in (tempfile.gettempdir(), config.TEMP_DIR, config.PERSISTENT_TEMP_DIR)]
    except OSError:
        return None
    return min(first[1], max(free // 2 if disk == first[0] else free for disk, free in ours))


def _check_announced(size: int, is_upload: bool) -> None:
    """A body whose size is known before it's read."""
    if is_upload:
        _check_upload(size)
    elif size > MAX_TEXT_BYTES:
        raise TooMuch(TOO_MUCH_TEXT)


def _check_upload(size: int) -> None:
    most = config_limits.MAX_UPLOAD_GB * GB
    if 0 < most < size:
        raise TooMuch(f"This upload is {_gb(size)} and the server takes up to {_gb(most)}. {_WAY_OUT}")
    room = _room()
    if room is not None and size > room:
        text = f"The server's disk has no room for this upload of {_gb(size)}. The largest that fits now is {_gb(room)}."
        raise TooMuch(text, 507, "no_disk_space")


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
            raise TooMuch(f"This upload is over the server's limit of {_gb(most)}. {_WAY_OUT}" if is_upload else TOO_MUCH_TEXT)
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


def _refused(message: str) -> ClientError:
    logger.warning("[Limits] Refused with 413: %s", message)
    return ClientError(message, 413, "too_large")


def check_text(fields: dict) -> None:
    """All the text fields of a form together. Its files don't count."""
    if sum(len(value) for value in fields.values() if isinstance(value, str)) > MAX_TEXT_BYTES:
        raise _refused(TOO_MUCH_TEXT)


def check_length(seconds: Optional[float]) -> None:
    """The length of the audio, uploaded or read by the server itself."""
    hours, most = (seconds or 0) / 3600, config_limits.MAX_AUDIO_HOURS
    if 0 < most < hours:
        text = f"This audio is {_number(hours)} hours long and the server takes up to {_number(most)} hours."
        raise _refused(f"{text} Split the file, or raise MAX_AUDIO_HOURS.")
