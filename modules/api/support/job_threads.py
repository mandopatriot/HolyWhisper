"""Threads for the jobs, apart from the shared ones that answer the dashboard, /status and other quick requests."""

import anyio

# A job holds its thread while it waits for its turn, and waiting jobs keep waking each other. So more threads make the
# server slower: with 100 waiting jobs, GET / took 7 s. A job beyond the limit waits without a thread.
_LIMIT = 40

TRANSCRIPTIONS = anyio.CapacityLimiter(_LIMIT)
#: Their own, because a detection goes ahead of the waiting transcriptions.
DETECTIONS = anyio.CapacityLimiter(_LIMIT)
