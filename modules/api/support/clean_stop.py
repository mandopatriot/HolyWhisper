"""Runs the server so that a stop drops the jobs instead of waiting for them.

uvicorn waits for every open request, and a transcription outlasts the 10 seconds Docker allows. Docker then
killed the server, and the history never heard of the job.
"""

import contextlib
import logging
import multiprocessing
import os
import socket
import sys
import threading

import uvicorn

from modules.core import config, job_temp
from modules.inference import scheduler, stopping
from modules.inference.scheduler import abandoned

logger = logging.getLogger(__name__)

#: How long the jobs get. Docker kills the container 10 seconds after the signal.
_STOP_SEC = 7.0
#: And after that, writing the jobs that were cut off to the history.
_SAVE_SEC = 1.0
#: What uvicorn.run exits with when the server never started, such as on a port in use.
_STARTUP_FAILURE = 3


def _jobs() -> str:
    """The jobs the server still has, for the log."""
    with scheduler.STATE.task_registry_lock:
        return ", ".join(f"{task.get('filename')} ({task.get('stage')})" for task in scheduler.STATE.task_registry.values())


def _end_now() -> None:
    """End the process over whatever can't be interrupted: a slow FFmpeg step, or a model load in this process."""
    limit = threading.Timer(_SAVE_SEC, os._exit, (0,))
    limit.daemon = True
    limit.start()
    logger.warning("[Stop] Still busy after %.0f s, ending anyway: %s", _STOP_SEC, _jobs() or "no job")
    with scheduler.STATE.task_registry_lock:  # a job still at work can't change its status before it is saved
        jobs = tuple(scheduler.STATE.task_registry.items())
        for task_id, task in jobs:
            task.update(abandoned.outcome())
            scheduler.finalize_stale_task(task_id)
    for worker in multiprocessing.active_children():
        worker.kill()
    # Up to 11 GB for a long film, and a start within a minute leaves the folder: it could be a new job's.
    for task_id, _ in jobs:
        job_temp.remove_job_dir(config.PERSISTENT_DIR, task_id)
    os._exit(0)


class _Server(uvicorn.Server):
    """uvicorn's server with its shutdown made short."""

    def __init__(self, server_config: uvicorn.Config) -> None:
        super().__init__(server_config)
        #: Started by the stop and never cancelled: leaving Python can hang as well, on a thread still in a library call.
        self.deadline = threading.Timer(_STOP_SEC, _end_now)
        self.deadline.daemon = True

    async def startup(self, sockets=None) -> None:
        """uvicorn doesn't say where it runs when it is handed an open port."""
        await super().startup(sockets)
        if sockets is not None:
            self._log_started_message(sockets)

    async def shutdown(self, sockets=None) -> None:
        """Close the port, drop the jobs and close their connections, then let uvicorn finish.

        Closed, not answered: Bazarr sends a job again after a lost connection, but reads any answer as the subtitle.
        """
        self.deadline.start()
        for server in self.servers:
            server.close()
        logger.info("[Stop] Stopping. Jobs dropped: %s", _jobs() or "none")
        stopping.REQUESTED.set()
        for connection in tuple(self.server_state.connections):
            connection.transport.close()
        await super().shutdown(sockets)


def serve(app, host: str, port: int, sockets: list[socket.socket] | None = None) -> None:
    """Serve ``app`` until a stop signal, as uvicorn.run does. ``sockets`` is the port if it is open already.

    uvicorn's own request lines are off, since the app logs every request itself. So are WebSockets, which the app
    doesn't have: an attempt is a plain request to it.
    """
    server = _Server(uvicorn.Config(app, host=host, port=port, log_config=None, access_log=False, ws="none"))
    with contextlib.suppress(KeyboardInterrupt):
        server.run(sockets)
    if not server.started:
        sys.exit(_STARTUP_FAILURE)
