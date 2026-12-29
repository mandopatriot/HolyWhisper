"""A full temp folder, or a full disk under it, is answered with 503 ``no_temp_space``: the file is fine and a later try can work."""

import errno
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException

from modules.api.support import limits
from modules.api.support.client_errors import ClientError
from modules.core.utils_helpers import NoTempSpaceError

_FULL = (errno.ENOSPC, errno.EDQUOT)


def is_full(error: Optional[BaseException]) -> bool:
    """Whether something failed because the disk or the quota is full."""
    return isinstance(error, NoTempSpaceError) or (isinstance(error, OSError) and error.errno in _FULL)


def refusal() -> ClientError:
    """What the client is told."""
    return ClientError("The server's temp folder is full.", 503, "no_temp_space")


def named(error: Exception) -> Exception:
    """The refusal in place of an error that a full disk caused, any other error as it is."""
    return refusal() if is_full(error) else error


def answer_for_uploads(app: FastAPI) -> None:
    """Give the same answer when an upload doesn't fit while it arrives. FastAPI calls that a body it can't parse."""

    @app.exception_handler(HTTPException)
    async def _answer(request: Request, error: HTTPException) -> Response:
        if limits.is_long_field(error):
            return limits.TooMuch(limits.TOO_MUCH_TEXT).answer()
        if not is_full(error.__cause__):
            return await http_exception_handler(request, error)
        full = refusal()
        return JSONResponse({"error": str(full), "reason": full.reason}, full.status_code)
