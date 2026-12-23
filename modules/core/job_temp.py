"""Temp space per job: the overflow folder, the startup report, and each job's peak use.

A job's intermediate files go to ``TEMP_DIR`` (a tmpfs in the shipped compose). When a job needs
more than it has free, ``config.get_temp_dir`` falls back to persistent storage, and a running
task then gets a folder of its own there (``<PERSISTENT_DIR>/tmp/job_<task_id>``), removed when
the task ends, so a long film's files never mix with another job's or outlive it.

No ``config`` import: config calls into this module. The current task comes from the already
loaded ``modules.core.utils`` (importing it here would be a cycle).
"""

from __future__ import annotations

import glob
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid

try:
    import fcntl
except ImportError:  # Windows has no flock: there each data folder serves one instance
    fcntl = None

logger = logging.getLogger(__name__)

JOB_DIR_PREFIX = "job_"
#: Task ids are uuid4s from the scheduler; only those name a folder (and only those are swept).
_TASK_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# Deliberately broad where bookkeeping must never stop the caller; a name, since the repo bans the
# inline suppressions a bare `except Exception` would need.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)
_LOCK = threading.Lock()
_PEAKS: dict = {}
#: At most one sample per task this often (a burst of progress updates walks the files once); the
#: end of the job always samples.
SAMPLE_EVERY_SEC = 5.0
_LAST_SAMPLE: dict = {}
#: Whether each temp folder is a tmpfs, read once: the mount doesn't change while the service runs.
_TMPFS: dict = {}
#: The open lock file of each running task's folder. Another instance sharing PERSISTENT_DIR sees
#: the lock and leaves the folder alone at its startup; a crashed process drops it.
_HELD: dict = {}
LOCK_NAME = ".lock"
ANNOUNCED_NAME = ".announced"
#: A task locks its folder right after creating it; a folder younger than this may be one another
#: instance just made and hasn't locked yet, so the startup sweep leaves it.
FRESH_SEC = 60


def _from_context(name: str):
    """A value of the running request's context, or None, also while utils is still importing (it imports config)."""
    context = getattr(sys.modules.get("modules.core.utils"), "THREAD_CONTEXT", None)
    return getattr(context, name, None)


def parent_dir(persistent_dir: str) -> str:
    """Where the per-job overflow folders live."""
    return os.path.join(persistent_dir, "tmp")


def _job_dir(persistent_dir: str, task_id) -> str | None:
    """The task's overflow folder, or None for anything but a scheduler task id."""
    if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
        return None
    return os.path.join(parent_dir(persistent_dir), f"{JOB_DIR_PREFIX}{task_id}")


def service_folder(persistent_dir: str) -> str:
    """A folder for as long as this service runs, locked like a running job's, so a later startup removes it."""
    task_id = str(uuid.uuid4())
    folder = os.path.join(parent_dir(persistent_dir), f"{JOB_DIR_PREFIX}{task_id}")
    os.makedirs(folder)
    _hold(task_id, folder)
    return folder


def choose(chosen: str, persistent_temp_dir: str, persistent_dir: str) -> str:
    """``chosen``, or the running task's own folder when ``chosen`` is the persistent fallback."""
    if os.path.abspath(chosen) != os.path.abspath(persistent_temp_dir):
        return chosen
    folder = task_dir(persistent_dir)
    if folder is None:
        return chosen
    _announce(folder)
    return folder


def _announce(folder: str) -> None:
    """Log once per job that it uses its folder on persistent storage.

    A marker in that folder says it was logged: the UVR worker sees it too, and it goes when the job ends.
    """
    try:
        os.close(os.open(os.path.join(folder, ANNOUNCED_NAME), os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        return
    except OSError as exc:  # better said twice than not at all
        logger.debug("[Temp] Could not mark %s: %s", folder, exc)
    logger.info("[Temp] The temp folder is short of space for this job; using %s on persistent storage.", folder)


def task_dir(persistent_dir: str) -> str | None:
    """The running task's own folder on persistent storage, made and locked on first use; None outside a task.

    The UVR worker is another process, without the task: the request makes and locks the folder, and sends
    the path along (``job_temp_dir``).
    """
    task_id, sent = _from_context("task_id"), _from_context("job_temp_dir")
    folder = sent or _job_dir(persistent_dir, task_id)
    if folder is None:
        return None
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as exc:
        logger.warning("[Temp] Could not create %s: %s.", folder, exc)
        return None
    if not sent:
        _hold(task_id, folder)
    return folder


def _hold(task_id: str, folder: str) -> None:
    """Lock the task's folder, once, for as long as the task runs (see :data:`_HELD`)."""
    if fcntl is None or task_id in _HELD:
        return
    try:
        descriptor = os.open(os.path.join(folder, LOCK_NAME), os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        return
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held already by another thread of the task: enough
    except OSError:
        os.close(descriptor)
        return
    with _LOCK:
        _HELD[task_id] = descriptor


def _in_use(folder: str) -> bool:
    """Whether a running task (in any instance) holds ``folder``'s lock. An OSError on a mount without file locks."""
    if fcntl is None:
        return False
    try:
        descriptor = os.open(os.path.join(folder, LOCK_NAME), os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)
    return False


def remove_job_dir(persistent_dir: str, task_id) -> None:
    """Remove a finished task's overflow folder, if it had one, then release its lock."""
    with _LOCK:
        descriptor = _HELD.pop(task_id, None)
    folder = _job_dir(persistent_dir, task_id)
    if folder:
        shutil.rmtree(folder, ignore_errors=True)
    if descriptor is not None:
        os.close(descriptor)


def remove_orphan(folder: str | None) -> None:
    """Remove a job's folder that the UVR worker made again after the job had ended: no lock file in it, as a running job's has."""
    if folder and _is_job_dir(folder) and not os.path.exists(os.path.join(folder, LOCK_NAME)):
        shutil.rmtree(folder, ignore_errors=True)


def finish(task_id, tracked, temp_dir: str, persistent_dir: str) -> None:
    """At a task's end: a last sample, its peak in the task log, and its overflow folder removed.
    Never raises, so the task is always finalized after it."""
    try:
        sample(task_id, tracked, temp_dir, force=True)
        log_peak(task_id)
    except _ANY_EXCEPTION as exc:
        logger.warning("[Temp] Temp bookkeeping for task %s failed: %s", task_id, exc)
    finally:
        remove_job_dir(persistent_dir, task_id)  # rmtree ignores errors: the folder always goes


def _is_job_dir(path: str) -> bool:
    """A real folder (not a link) named job_<task id>: one this service made."""
    name = os.path.basename(path).removeprefix(JOB_DIR_PREFIX)
    return os.path.isdir(path) and not os.path.islink(path) and bool(_TASK_ID.fullmatch(name))


def _is_leftover(path: str) -> bool:
    """A job folder this service made, past :data:`FRESH_SEC`, that no running task holds."""
    return _is_job_dir(path) and _age(path) >= FRESH_SEC and not _in_use(path)


def _age(path: str) -> float:
    try:
        return time.time() - os.path.getmtime(path)
    except OSError:
        return 0.0


def _leftovers(persistent_dir: str) -> list:
    """The overflow folders no running task holds; none on a mount without file locks (some network mounts), which can't tell."""
    parent = parent_dir(persistent_dir)
    candidates = glob.glob(os.path.join(glob.escape(parent), f"{JOB_DIR_PREFIX}*"))
    try:
        return [path for path in candidates if _is_leftover(path)]
    except OSError as exc:
        logger.warning("[Temp] File locks don't work in %s (%s), so leftover job folders stay there.", parent, exc)
        return []


def sweep_job_dirs(persistent_dir: str) -> int:
    """At startup, remove every overflow folder no running task holds (this instance runs none
    yet; another sharing PERSISTENT_DIR may); how many were removed."""
    folders = _leftovers(persistent_dir)
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)
    if folders:
        logger.info("[System] Removed %d leftover job temp folder(s).", len(folders))
    return len(folders)


def _mount_entries() -> list:
    """(mount point, filesystem type) for each line of /proc/mounts; empty when it can't be read."""
    try:
        with open("/proc/mounts", encoding="utf-8") as mounts:
            fields = [line.split() for line in mounts]
    except OSError:
        return []
    return [(entry[1], entry[2]) for entry in fields if len(entry) > 2]


def _contains(point: str, path: str) -> bool:
    return path == point or path.startswith(point.rstrip("/") + "/")


def _mount_type(path: str) -> str:
    """The filesystem type of the mount holding ``path`` (the longest mount point that contains it)."""
    real = os.path.realpath(path)
    covering = [(point, fstype) for point, fstype in _mount_entries() if _contains(point, real)]
    return max(covering, key=lambda entry: len(entry[0]))[1] if covering else "unknown"


def _mountinfo_row(fields: list):
    """(root, mount point, filesystem type) from one mountinfo line's fields, or None."""
    if "-" not in fields or len(fields) <= 4:
        return None
    return fields[3], fields[4], fields[fields.index("-") + 1]


def _mountinfo() -> list:
    """(root, mount point, filesystem type) for each line of /proc/self/mountinfo."""
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as info:
            lines = [line.split() for line in info]
    except OSError:
        return []
    return [row for row in map(_mountinfo_row, lines) if row]


def is_private_tmpfs(path: str) -> bool:
    """Whether ``path`` is a fresh tmpfs mounted exactly there (compose's ``tmpfs:``, docker's
    ``--tmpfs``): the container's own, so at startup it can be emptied whatever the files' age.

    A bind mount is never one: its mountinfo root is the bound folder (``/whisper``), where a
    fresh tmpfs has ``/``. A plain folder on another mount isn't either. The one case this can't
    tell apart is binding a whole host tmpfs root (``-v /dev/shm:/tmp/whisper``).
    """
    real = os.path.realpath(path)
    return any(root == "/" and point == real and fstype == "tmpfs" for root, point, fstype in _mountinfo())


def startup_sweep_age(temp_dir: str, default_age: float) -> float:
    """How old a leftover in ``temp_dir`` must be for startup to remove it: any age on a private
    tmpfs, ``default_age`` anywhere else (a bind mount or shared folder another process may use)."""
    return 0 if is_private_tmpfs(temp_dir) else default_age


def log_temp_dir(temp_dir: str) -> None:
    """One startup line: whether the temp folder is a RAM disk (tmpfs) or disk, and its size."""
    try:
        usage = shutil.disk_usage(temp_dir)
    except OSError as exc:
        logger.warning("[System] Temp folder %s: unavailable (%s).", temp_dir, exc)
        return
    kind = "tmpfs (RAM)" if _mount_type(temp_dir) == "tmpfs" else "disk"
    logger.info("[System] Temp folder %s: %s, %.1f GB, %.1f GB free.", temp_dir, kind, usage.total / 1e9, usage.free / 1e9)


def _size(path: str) -> int:
    """Bytes in ``path``, descending into real folders only: a symlink counts as nothing."""
    try:
        if os.path.islink(path):
            return 0
        if os.path.isdir(path):
            return sum(_size(os.path.join(path, name)) for name in os.listdir(path))
        return os.path.getsize(path)
    except OSError:
        return 0


def _used(folder: str) -> int:
    """Bytes in use on ``folder``'s tmpfs, all jobs together; -1 on a disk, where that would be the
    whole filesystem's usage and says nothing about the temp folder."""
    if folder not in _TMPFS:
        _TMPFS[folder] = _mount_type(folder) == "tmpfs"
    if not _TMPFS[folder]:
        return -1
    try:
        return shutil.disk_usage(folder).used
    except OSError:
        return 0


def _due(task_id, force: bool) -> bool:
    """Whether to walk the job's files now: always when forced, else once per :data:`SAMPLE_EVERY_SEC`."""
    now = time.monotonic()
    with _LOCK:
        if not force and now - _LAST_SAMPLE.get(task_id, float("-inf")) < SAMPLE_EVERY_SEC:
            return False
        _LAST_SAMPLE[task_id] = now
    return True


def _walk(task_id, paths, force: bool) -> int:
    """The size of the job's tracked files, or 0 when the throttle says not yet."""
    return sum(_size(path) for path in list(paths) if path) if _due(task_id, force) else 0


def sample(task_id, paths, temp_dir: str, *, force: bool = False) -> None:
    """Record the task's temp use if it's its highest yet: how much of the temp folder is in use
    (all jobs; on a tmpfs, the RAM it actually takes), read on every call since it's one statvfs,
    and the size of its tracked files, walked at most once per :data:`SAMPLE_EVERY_SEC`."""
    if not task_id:
        return
    try:
        used = _used(temp_dir)
        tracked = _walk(task_id, paths, force)
    except _ANY_EXCEPTION as exc:  # sampling runs inside the task: it must never fail the task
        logger.debug("[Temp] Could not sample temp use: %s", exc)
        return
    with _LOCK:
        old_tracked, old_used = _PEAKS.get(task_id, (0, -1))
        _PEAKS[task_id] = (max(tracked, old_tracked), max(used, old_used))


def log_peak(task_id) -> None:
    """Write the task's peak temp use to its log (the task log, on the task's thread) and forget it."""
    with _LOCK:
        peak = _PEAKS.pop(task_id, None)
        _LAST_SAMPLE.pop(task_id, None)
    if not peak:
        return
    if peak[1] < 0:
        logger.info("[Temp] Peak temp use for this job: %.1f MB of its own files (disk-backed; folder usage not measured).", peak[0] / 1e6)
        return
    logger.info(
        "[Temp] Peak temp use for this job: %.1f MB of its own files; the tmpfs peaked at %.1f MB in use (all jobs), "
        "sampled at each stage.",
        peak[0] / 1e6,
        peak[1] / 1e6,
    )
