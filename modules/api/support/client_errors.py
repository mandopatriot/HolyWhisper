"""The one exception whose message goes back to the client."""


class ClientError(ValueError):
    """A request the client can fix: a 400, or another ``status_code``, whose message says what to change.

    Raise it only with text the service wrote (it may quote what the client sent, never a server
    path). Any other exception, a library's ValueError included, is answered with a generic message
    and an error id, since its text can name internal paths (CodeQL py/stack-trace-exposure).
    A ValueError subclass, so code that catches ValueError around these checks still does.
    """

    def __init__(self, message: str, status_code: int = 400, reason: str = ""):
        super().__init__(message)
        self.status_code = status_code
        #: A word for the client's program to act on, next to the message.
        self.reason = reason
