"""The one exception whose message goes back to the client."""


class ClientError(ValueError):
    """A request the client can fix: a 400 whose message says what to change.

    Raise it only with text the service wrote (it may quote what the client sent, never a server
    path). Any other exception, a library's ValueError included, is answered with a generic message
    and an error id, since its text can name internal paths (CodeQL py/stack-trace-exposure).
    A ValueError subclass, so code that catches ValueError around these checks still does.
    """
