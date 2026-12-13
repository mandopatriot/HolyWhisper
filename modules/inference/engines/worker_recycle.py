"""When to recycle the isolated INTEL-WHISPER worker: past a GPU-memory limit, or every N word requests.

With word timestamps, OpenVINO GenAI keeps the GPU memory it needed for the longest token
run decoded in one 30 s window and never releases it (openvinotoolkit/openvino.genai#5263).
On an Arc A380 one worker passed the card's 6 GB over a few hundred word requests and went
on spilling into system memory, and decoding slowed from about 0.1x to over 2x real time;
a restart brought it straight back. Recycling the worker between requests frees all of it
for the cost of one pipeline rebuild (about 5 s). Other engines are never recycled here.
"""

from __future__ import annotations

import logging
from typing import Optional

from modules.core import config_intel

logger = logging.getLogger(__name__)

ENGINE = "INTEL-WHISPER"

#: A reading must have grown at least this much since the first one after the load before the
#: limit can recycle the worker, so a limit set below what the model alone needs cannot
#: recycle it after every request.
MIN_GROWTH_MB = 256.0


class RecyclePolicy:
    """Request and GPU-memory bookkeeping for one worker process, shared by every unit using it.

    Called only for requests the worker finished (it sends its reading after the last
    segment), from inside the channel's stream, so calls for one worker are serialized.
    """

    def __init__(self, engine_type: str) -> None:
        self.active = engine_type == ENGINE
        self.generation: Optional[int] = None
        self.first_mb: Optional[float] = None
        self.requests = 0
        self.word_requests = 0

    def reset(self, generation: Optional[int] = None) -> None:
        """Forget the previous worker's readings and start counting for ``generation``."""
        self.generation = generation
        self.first_mb = None
        self.requests = 0
        self.word_requests = 0

    def after_request(self, gpu_mb: Optional[float], word_timestamps: bool, generation: int = 0) -> Optional[str]:
        """Record one finished request on worker ``generation``; return why to recycle now, or None.

        ``gpu_mb`` is None when the worker could not read its GPU memory (no DRM fdinfo).
        """
        if not self.active:
            return None
        if generation != self.generation:
            self.reset(generation)
        self.requests += 1
        self.word_requests += int(bool(word_timestamps))
        if gpu_mb is None:
            return self._by_count()
        if self.first_mb is None:
            self.first_mb = gpu_mb
        logger.info(
            "[Isolated] %s worker GPU memory: %.0f MiB after %d request(s) since load (first reading %.0f MiB).",
            ENGINE,
            gpu_mb,
            self.requests,
            self.first_mb,
        )
        return self._by_memory(gpu_mb)

    def _by_memory(self, gpu_mb: float) -> Optional[str]:
        limit = config_intel.INTEL_WORKER_GPU_MEM_LIMIT_MB
        if not limit or gpu_mb < limit or gpu_mb - self.first_mb < MIN_GROWTH_MB:
            return None
        return (
            f"GPU memory {gpu_mb:.0f} MiB >= INTEL_WORKER_GPU_MEM_LIMIT_MB={limit} "
            f"(first reading {self.first_mb:.0f} MiB, {self.requests} request(s) since load)"
        )

    def _by_count(self) -> Optional[str]:
        every = config_intel.INTEL_WORKER_RECYCLE_REQUESTS
        if not every or self.word_requests < every:
            return None
        return f"{self.word_requests} word-timestamp request(s) since load >= INTEL_WORKER_RECYCLE_REQUESTS={every} (GPU memory unreadable)"


_POLICIES: dict[str, RecyclePolicy] = {}


def policy_for(worker_key: str, engine_type: str) -> RecyclePolicy:
    """The one policy for the worker behind ``worker_key`` (isolated_engine.channel_for's key)."""
    return _POLICIES.setdefault(worker_key, RecyclePolicy(engine_type))
