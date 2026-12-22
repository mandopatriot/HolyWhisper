"""audio-separator's chunk folder, moved off the container's root filesystem.

Audio longer than ``UVR_CHUNK_DURATION`` is separated in pieces, and audio-separator keeps the pieces and
their stems in a folder it makes under the system temp root: about 2.5 GB for a two-hour film, left there
when the worker crashes. Its one call for that folder takes no setting, so it is answered here: the job's
own folder on persistent storage, which goes with the job (job_temp).
"""

import tempfile

from modules.core import config, job_temp

#: What audio-separator names the folder; every other caller's folder is made as asked.
PREFIX = "audio-separator-chunks-"


def install() -> None:
    """Answer audio-separator's call for a chunk folder, once per process."""
    make = tempfile.mkdtemp
    if getattr(make, "answers_chunk_folders", False):
        return

    def mkdtemp(*args, **kwargs):
        if kwargs.get("prefix") == PREFIX and not kwargs.get("dir"):
            kwargs["dir"] = job_temp.task_dir(config.PERSISTENT_DIR)
        return make(*args, **kwargs)

    setattr(mkdtemp, "answers_chunk_folders", True)
    tempfile.mkdtemp = mkdtemp
