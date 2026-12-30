"""The public /status view: what an unauthenticated caller may see of the service's tasks.

/status is the operational view (the dashboard's counters and the plugin's busy check). A task's
transcript, logs, caller details, request body and paths are behind the admin guard instead:
/history and /system/tasks/{task_id}.
"""

import os

#: The task fields /status shows. The plugin finds its own task by filename and reads status and
#: video_duration, so those names stay. isolation_skipped is one of four fixed words; the reason behind it,
#: which can name a folder, is isolation_skip_reason in /history only.
PUBLIC_TASK_FIELDS = (
    "task_id",
    "type",
    "status",
    "stage",
    "progress",
    "unit_id",
    "unit_name",
    "video_duration",
    "current_position",
    "start_time",
    "start_active",
    "start_inference",
    "is_priority",
    "isolation_skipped",
    "filename",
    "isolation",
    "isolation_cpu_reason",  # but not isolation_skip_reason, which can name a folder
)


def public_task(task: dict) -> dict:
    """``task`` with only its public fields, and ``filename`` reduced to its base name."""
    shown = {name: task[name] for name in PUBLIC_TASK_FIELDS if name in task}
    if shown.get("filename"):
        # The base name only, never a directory: Windows separators too.
        shown["filename"] = os.path.basename(str(shown["filename"]).replace("\\", "/"))
    return shown


def keep_public_fields(stats: dict) -> None:
    """Trim a /status payload in place: tasks keep their public fields, and the history list goes."""
    stats["tasks"] = [public_task(task) for task in stats.get("tasks", [])]
    stats.pop("history", None)
