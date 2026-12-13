"""When to recycle the isolated INTEL-WHISPER worker: past a GPU-memory limit, or every N word requests.

With word timestamps, OpenVINO GenAI keeps the GPU memory it needed for the longest token
run decoded in one 30 s window and never releases it (openvinotoolkit/openvino.genai#5263).
On an Arc A380 one worker passed the card's 6 GB over a few hundred word requests and went
on spilling into system memory, and decoding slowed from about 0.1x to over 2x real time;
a restart brought it straight back. Recycling the worker between requests frees all of it
for the cost of one pipeline rebuild (about 5 s). Other engines are never recycled here.

The limit is INTEL_WORKER_GPU_MEM_LIMIT_MB when set; otherwise the card's reported memory
minus INTEL_WORKER_GPU_MEM_HEADROOM_MB (5500 MiB on the A380), or 5500 MiB when the card's
memory cannot be read or the GPU is integrated (its reported memory is a share of system
RAM). Growth is measured from the lowest reading since load, not the first: the first one
still holds first-request transients. Every recycle is counted and logged with
how many happened in the last hour, so the limit can be tuned from the log.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Callable, NamedTuple, Optional

from modules.core import config_intel

logger = logging.getLogger(__name__)

ENGINE = "INTEL-WHISPER"

#: A reading must have grown at least this much above the lowest one since the load before the
#: limit can recycle the worker, so a limit set below what the model alone needs cannot
#: recycle it after every request.
MIN_GROWTH_MB = 256.0

#: The limit when it is neither set nor sizable from the card: the one measured on an Arc
#: A380 (6 GB), which keeps it clear of spilling into system memory.
FALLBACK_LIMIT_MB = 5500

_HOUR_SEC = 3600.0

#: The shortest span the average recycle rate is taken over (one minute), so a recycle in the
#: first seconds after start does not report an absurd rate.
_MIN_RATE_HOURS = 1 / 60


class Card(NamedTuple):
    """The worker's GPU as OpenVINO reports it: total memory in MiB (None if unknown), integrated or not."""

    mb: Optional[float] = None
    integrated: bool = False


def gpu_mem_limit(card: Card = Card()) -> tuple[int, str]:
    """``(limit in MiB, where it came from)`` for a worker on ``card``."""
    explicit = config_intel.INTEL_WORKER_GPU_MEM_LIMIT_MB
    if explicit is not None:
        return explicit, "INTEL_WORKER_GPU_MEM_LIMIT_MB"
    if card.integrated:
        # Its reported memory is a share of system RAM (often 8-30 GB): sized from that, the
        # worker would almost never recycle and #5263's growth would eat system memory.
        return FALLBACK_LIMIT_MB, "integrated GPU, whose reported memory is shared system RAM; the A380 default"
    if not card.mb:
        return FALLBACK_LIMIT_MB, "card memory unknown, the A380 default"
    headroom = config_intel.INTEL_WORKER_GPU_MEM_HEADROOM_MB
    if card.mb > headroom:
        return round(card.mb - headroom), f"card {card.mb:.0f} MiB - INTEL_WORKER_GPU_MEM_HEADROOM_MB={headroom}"
    # A headroom as large as the card leaves nothing to size from; never go above the card.
    return round(card.mb), f"card {card.mb:.0f} MiB, INTEL_WORKER_GPU_MEM_HEADROOM_MB={headroom} is not below it"


class RecyclePolicy:
    """Request and GPU-memory bookkeeping for one worker process, shared by every unit using it.

    Called only for requests the worker finished (it sends its reading after the last
    segment), from inside the channel's stream, so calls for one worker are serialized.
    Readings and counts are per worker generation; the recycle count spans them all.
    """

    def __init__(self, engine_type: str, clock: Callable[[], float] = time.monotonic) -> None:
        self.active = engine_type == ENGINE
        self._clock = clock
        self._started = clock()
        self.recycles = 0
        self._recent: deque[float] = deque()
        self.reset()

    def reset(self, generation: Optional[int] = None) -> None:
        """Forget the previous worker's readings and start counting for ``generation``."""
        self.generation = generation
        self.low_mb: Optional[float] = None
        self.limit: Optional[tuple[int, str]] = None
        self.requests = 0
        self.word_requests = 0

    def after_request(self, gpu_mb: Optional[float], word_timestamps: bool, generation: int = 0, card: Card = Card()) -> Optional[str]:
        """Record one finished request on worker ``generation``; return why to recycle now, or None.

        ``gpu_mb`` is None when the worker could not read its GPU memory (no DRM fdinfo), and
        ``card.mb`` when it could not read the card's (not on a GPU).
        """
        if not self.active:
            return None
        if generation != self.generation:
            self.reset(generation)
        self.requests += 1
        self.word_requests += int(bool(word_timestamps))
        reason = self._by_count() if gpu_mb is None else self._by_memory(gpu_mb, card)
        if reason is not None:
            self._count_recycle()
        return reason

    def _by_memory(self, gpu_mb: float, card: Card) -> Optional[str]:
        limit, source = self._note_reading(gpu_mb, card)
        if not limit or gpu_mb < limit or gpu_mb - self.low_mb < MIN_GROWTH_MB:
            return None
        return (
            f"GPU memory {gpu_mb:.0f} MiB >= limit {limit} MiB ({source}); "
            f"lowest reading {self.low_mb:.0f} MiB, {self.requests} request(s) since load"
        )

    def _note_reading(self, gpu_mb: float, card: Card) -> tuple[int, str]:
        """Size this worker's limit on its first reading, track the lowest one, log both; return the limit."""
        if self.limit is None:
            self.limit = gpu_mem_limit(card)
            logger.info("[Isolated] %s worker GPU memory limit: %d MiB (%s).", ENGINE, *self.limit)
        self.low_mb = gpu_mb if self.low_mb is None else min(self.low_mb, gpu_mb)
        logger.info(
            "[Isolated] %s worker GPU memory: %.0f MiB after %d request(s) since load (lowest reading %.0f MiB).",
            ENGINE,
            gpu_mb,
            self.requests,
            self.low_mb,
        )
        return self.limit

    def _by_count(self) -> Optional[str]:
        every = config_intel.INTEL_WORKER_RECYCLE_REQUESTS
        if not every or self.word_requests < every:
            return None
        return f"{self.word_requests} word-timestamp request(s) since load >= INTEL_WORKER_RECYCLE_REQUESTS={every} (GPU memory unreadable)"

    def _count_recycle(self) -> None:
        """Count this recycle and log the rate: in the last hour, and on average since start."""
        now = self._clock()
        self.recycles += 1
        self._recent.append(now)
        while now - self._recent[0] > _HOUR_SEC:
            self._recent.popleft()
        hours = (now - self._started) / _HOUR_SEC
        logger.info(
            "[Isolated] %s worker recycle #%d: %d in the last hour, %.1f per hour over %.2f h since start.",
            ENGINE,
            self.recycles,
            len(self._recent),
            self.recycles / max(hours, _MIN_RATE_HOURS),
            hours,
        )


_POLICIES: dict[str, RecyclePolicy] = {}


def policy_for(worker_key: str, engine_type: str) -> RecyclePolicy:
    """The one policy for the worker behind ``worker_key`` (isolated_engine.channel_for's key)."""
    return _POLICIES.setdefault(worker_key, RecyclePolicy(engine_type))
