"""Threads for the jobs, apart from the shared ones that answer the dashboard, /status and other quick requests."""

import anyio

# A job holds its thread while it waits for its turn. A job beyond the limit waits without one.
_LIMIT = 40

TRANSCRIPTIONS = anyio.CapacityLimiter(_LIMIT)
#: Their own, because a detection goes ahead of the waiting transcriptions.
DETECTIONS = anyio.CapacityLimiter(_LIMIT)
