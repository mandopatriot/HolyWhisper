"""An in-request GPU memory guard for INTEL-WHISPER's English word-timestamp requests.

With word timestamps, OpenVINO GenAI keeps the memory of the longest token run any one window
has decoded (openvinotoolkit/openvino.genai#5263). At 448 tokens per window a looping window
raised the worker by about 1.5 GB on an Arc A380 and spilled it past the card during its own
request (window 8, film D: 5151 -> 6670 MiB of 5784), which the recycle between requests cannot
stop. 448 is also 8-14% faster than 224 with the same text. So, with ``INTEL_TOKEN_GUARD``:

- **between chunks** (each ``generate()`` call covers about 300 s), a chunk that ended at or over
  the recycle limit, and at least worker_recycle.MIN_GROWTH_MB above the lowest reading this
  request (the recycle's own rule), rebuilds the pipeline before the next chunk, so a spill lasts
  at most one chunk;
- **before each chunk**, ``speed`` decodes at 448; ``bounded`` decodes at 448 only while the
  card has ``INTEL_TOKEN_GUARD_LOOP_MB`` free, else at ``INTEL_TOKEN_GUARD_SAFE_CAP``.

Each chunk logs the cap, the GPU reading, the worker's RSS and the host's available memory and
swap, so a run shows whether memory grows beyond a request. It acts only on English requests
that decode word timestamps (asked for, on a pipeline built for them) and whose cap came from the
default: a set ``INTEL_MAX_NEW_TOKENS_EN`` or a request's own ``max_new_tokens`` turns it off for
that request. Off the GPU it does nothing. Without a GPU reading nothing is rebuilt, ``speed``
keeps 448 and ``bounded`` takes the safe cap.
"""

from __future__ import annotations

import gc
import logging
import os
from typing import Any, Optional

from modules.core import config_helpers, config_intel
from modules.inference.engines import gpu_memory, intel_tokens, worker_recycle

logger = logging.getLogger(__name__)

#: Whisper's own limit: no cap.
FULL_CAP = 448
#: Exit status of a worker whose pipeline could not be rebuilt: the parent sees a dead worker,
#: restarts it with a fresh process and handles the request as for any other worker death.
REBUILD_FAILED_EXIT = 70
#: Broad on purpose: any failure to load leaves the engine without a pipeline, so all are handled
#: alike. A tuple, as elsewhere in the repo, which bans bare ``except Exception`` pragmas.
_ANY_EXCEPTION: tuple = (Exception,)
#: The modes of INTEL_TOKEN_GUARD.
OFF, SPEED, BOUNDED = "off", "speed", "bounded"
MEMINFO = "/proc/meminfo"
STATUS = "/proc/self/status"


def applies(engine: Any, gen_config: Any, word_timestamps: bool) -> bool:
    """Whether the guard acts on this request (see the module docstring)."""
    mode = config_intel.INTEL_TOKEN_GUARD
    if mode == OFF or not _decodes_words(gen_config, word_timestamps):
        return False
    if config_intel.INTEL_MAX_NEW_TOKENS_EN is not None or getattr(engine, "requested_tokens", None):
        return False
    return _english_on_gpu(engine, gen_config)


def _decodes_words(gen_config: Any, requested: bool) -> bool:
    """Asked for, and set on the generation config (only where the pipeline was built for words)."""
    return bool(requested) and getattr(gen_config, "word_timestamps", False) is True


def _english_on_gpu(engine: Any, gen_config: Any) -> bool:
    on_gpu = str(getattr(engine, "device", "")).upper().startswith("GPU")
    return on_gpu and intel_tokens.is_english(getattr(gen_config, "language", None))


def _card(engine: Any) -> worker_recycle.Card:
    device = getattr(engine, "device", None)
    return worker_recycle.Card(gpu_memory.device_total_mb(device), gpu_memory.device_is_integrated(device))


def chunk_cap(card_mb: Optional[float], reading_mb: Optional[float]) -> int:
    """The cap for the next chunk: 448, or in ``bounded`` mode the safe cap when the card lacks room (or is unknown)."""
    mode = config_intel.INTEL_TOKEN_GUARD
    if mode == SPEED:
        return FULL_CAP
    has_room = card_mb is not None and reading_mb is not None and card_mb - reading_mb >= config_intel.INTEL_TOKEN_GUARD_LOOP_MB
    return FULL_CAP if has_room else config_intel.INTEL_TOKEN_GUARD_SAFE_CAP


def _kib_fields(path: str, names: tuple) -> dict:
    """``{name: MiB}`` for the ``Name: <n> kB`` lines of a /proc file; missing ones are left out."""
    found: dict = {}
    try:
        with open(path, encoding="ascii") as handle:
            for line in handle:
                name, _, value = line.partition(":")
                if name in names:
                    found[name] = int(value.split()[0]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return found


def host_memory() -> str:
    """The worker's RSS, and the host's available memory and swap in use, as a log fragment."""
    own = _kib_fields(STATUS, ("VmRSS",))
    host = _kib_fields(MEMINFO, ("MemAvailable", "SwapTotal", "SwapFree"))
    swap = host["SwapTotal"] - host["SwapFree"] if "SwapTotal" in host and "SwapFree" in host else None
    return f"RSS {_mib(own.get('VmRSS'))} MiB, host available {_mib(host.get('MemAvailable'))} MiB, swap used {_mib(swap)} MiB"


def _mib(value: Optional[float]) -> str:
    """A reading for the log: whole MiB, or ``?`` when it couldn't be read (never a misleading 0)."""
    return "?" if value is None else f"{value:.0f}"


class Guard:
    """One request's guard: the cap before each chunk, the rebuild after it."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.card = _card(engine)
        self.limit = worker_recycle.gpu_mem_limit(self.card)[0]
        self.rebuilds = 0
        #: The lowest reading this request (before each chunk, and after each rebuild).
        self.low: Optional[float] = None

    def _note(self, reading: Optional[float]) -> None:
        if reading is not None:
            self.low = reading if self.low is None else min(self.low, reading)

    def before_chunk(self, gen_config: Any, chunk: tuple) -> None:
        """Set the chunk's cap from the card and the current reading; log it with host memory."""
        reading = gpu_memory.own_gpu_memory_mb()
        self._note(reading)
        gen_config.max_new_tokens = chunk_cap(self.card.mb, reading)
        logger.info(
            "[Intel] Token guard (%s) chunk %d/%d: max_new_tokens %d, GPU %s MiB of %s, %s.",
            config_intel.INTEL_TOKEN_GUARD,
            chunk[0],
            chunk[1],
            gen_config.max_new_tokens,
            "?" if reading is None else f"{reading:.0f}",
            "?" if self.card.mb is None else f"{self.card.mb:.0f}",
            host_memory(),
        )

    def after_chunk(self, chunk: tuple) -> None:
        """Rebuild the pipeline when the chunk left the worker at or over the limit and grown (not after the last chunk).

        The growth floor is the recycle's (MIN_GROWTH_MB above the lowest reading this request):
        a worker that loads at or over the limit would otherwise rebuild after every chunk.
        """
        reading = gpu_memory.own_gpu_memory_mb()
        if not self._over_limit(reading) or chunk[0] >= chunk[1]:
            return
        self.engine.pipeline = None
        gc.collect()
        self._rebuild(chunk)
        self.rebuilds += 1
        after = gpu_memory.own_gpu_memory_mb()
        self._note(after)
        logger.warning(
            "[Intel] Token guard rebuilt the pipeline after chunk %d/%d: GPU %.0f MiB >= limit %d, now %s MiB (rebuild %d this request).",
            chunk[0],
            chunk[1],
            reading,
            self.limit,
            _mib(after),
            self.rebuilds,
        )

    def _over_limit(self, reading: Optional[float]) -> bool:
        """At or over the limit and grown; never with the recycle off (a limit of 0)."""
        if reading is None or not self.limit or reading < self.limit:
            return False
        return self.low is None or reading - self.low >= worker_recycle.MIN_GROWTH_MB

    def _rebuild(self, chunk: tuple) -> None:
        """Load the pipeline again; a failure (raised, or a load that logged and left none) ends the worker.

        An engine left without a pipeline would fail every later request with "not initialized"
        and never be recycled, since its GPU reading is now low. In a worker the process exits,
        so its parent restarts it and the request takes the existing died-worker path; in the
        API process (isolation off) the error is raised instead.
        """
        try:
            self.engine.rebuild_pipeline()
            error = None if self.engine.pipeline is not None else "the load left no pipeline"
        except _ANY_EXCEPTION as exc:
            error = f"{type(exc).__name__}: {exc}"
        if error is None:
            return
        logger.error("[Intel] Token guard could not rebuild the pipeline after chunk %d/%d (%s).", chunk[0], chunk[1], error)
        if config_helpers.is_worker_context():
            logger.error("[Intel] Ending the worker so it restarts with a fresh pipeline.")
            os._exit(REBUILD_FAILED_EXIT)
        raise RuntimeError(f"Intel Whisper pipeline could not be rebuilt between chunks: {error}")


class _Inactive:
    """The guard for a request it doesn't apply to: does nothing."""

    def before_chunk(self, gen_config: Any, chunk: tuple) -> None:
        """Nothing: the cap stays as intel_tokens set it."""

    def after_chunk(self, chunk: tuple) -> None:
        """Nothing: no rebuild."""


def for_request(engine: Any, gen_config: Any, word_timestamps: bool) -> Any:
    """A :class:`Guard` when it applies to this request (:func:`applies`), else one that does nothing."""
    return Guard(engine) if applies(engine, gen_config, word_timestamps) else _Inactive()
