"""Settings for the INTEL-WHISPER engine (OpenVINO GenAI).

Kept out of config.py, which is at its module-length limit. The engine reads these from here
directly, the way config_segmentation and config_nemo are read.
"""

import logging
import os
from typing import Optional

from modules.core import config_paths

logger = logging.getLogger(__name__)

#: Build the OpenVINO GenAI WhisperPipeline with word-level timestamps, so requests that ask
#: for ``word_timestamps=true`` get a ``words`` list on every segment, as faster-whisper
#: and PARAKEET already return.
#:
#: Off by default because it is not free. OpenVINO GenAI computes word timings from the
#: decoder's cross-attention (DTW over the model's alignment heads, the method of
#: OpenAI's reference Whisper), and it can only read those scores from a pipeline *built* for it: the constructor
#: property decomposes the decoder's fused cross-attention, and that decomposed decoder runs
#: for every request, including the ones that never ask for words. The DTW pass itself only
#: runs for requests that ask. Turn this on when a client needs word timings (subtitle
#: alignment, karaoke highlighting); leave it off for plain transcription.
INTEL_WORD_TIMESTAMPS = config_paths.bool_env("INTEL_WORD_TIMESTAMPS", False)

#: Seconds added to every INTEL word time, start and end. OpenVINO GenAI's DTW follows
#: OpenAI's reference Whisper exactly and, like it, puts words early by a steady amount. For large-v3:
#: 0.17 s at the start and 0.19 s at the end against Parakeet on film D, Arc A380, inside
#: phrases as well as after pauses, while Parakeet sat within 0.03 s of the film's human
#: subtitle. 0.17 s cut the mean absolute start error from 0.20 s to 0.12 s (held out on a
#: 37-minute episode: 0.19 s to 0.13 s). large-v3-turbo leads by less (INTEL_WORD_LEAD_TURBO_SEC).
#: Set, this one value applies to every model: 0 turns the correction off, and values outside
#: 0-0.5 s fall back to the default. Unset, each model gets its own measured lead.
INTEL_WORD_LEAD_SEC = config_paths.float_env("INTEL_WORD_LEAD_SEC", 0.17, minimum=0.0, maximum=0.5)
INTEL_WORD_LEAD_SET = bool(os.environ.get("INTEL_WORD_LEAD_SEC", "").strip())

#: large-v3-turbo's word lead. On 20 plugin-style windows (shows C, B and D; Arc
#: A380, 2026-12-17), with 0.17 s already added, turbo's word starts sat 0.090 s after Parakeet's
#: (median of 6786 words; ends 0.066 s) where large-v3's sat 0.018 s after (6734 words; ends
#: 0.002 s), on every title alike (0.054-0.095 s against -0.022-0.030 s). So turbo's DTW leads
#: by about 0.08 s, not 0.17 s, and 0.17 s moved its words late enough to trip a client's sync
#: threshold on a correct subtitle.
INTEL_WORD_LEAD_TURBO_SEC = 0.08

#: Keep the words of a drifted grid run (intel_words.drop_far_segments) instead of taking
#: them off as if it were a hallucination, so INTEL_SEGMENT_TIMING can move the run back onto
#: its speech. Off until it is confirmed on GPU output: a Korean episode on an Arc A380
#: returned a run of fourteen wordless 1-2 s grid segments about 6 s before the same lines in
#: a CPU decode, but the GPU's own word times there have not been seen yet. Either way, each
#: run found is logged with its segment and word times.
INTEL_KEEP_DRIFTED_GRID_WORDS = config_paths.bool_env("INTEL_KEEP_DRIFTED_GRID_WORDS", False)

#: The repetition penalty greedy decoding gets (OpenVINO GenAI's ``repetition_penalty``).
#:
#: 1.15 broke a runaway loop on the Spanish long-form clip (15 repeats of one phrase down to
#: 10), but it applies to every token the window has already produced, so ordinary speech
#: that repeats a word pays it too, and its cost to accuracy was never measured. Setting it
#: is how that is measured: 1.0 turns it off. It never applies under beam search, which
#: OpenVINO GenAI rejects it with. Values below 1.0 would reward repeats and are refused,
#: as is anything above 2.0, which suppresses common words outright.
INTEL_REPETITION_PENALTY = config_paths.float_env("INTEL_REPETITION_PENALTY", 1.15, minimum=1.0, maximum=2.0)


def _english_token_cap() -> Optional[int]:
    """INTEL_MAX_NEW_TOKENS_EN as a whole number from 1 to 448, or None (the engine device's default)."""
    raw = os.environ.get("INTEL_MAX_NEW_TOKENS_EN", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if 1 <= value <= 448 and value == int(value):
        return int(value)
    logger.warning(
        "[Config] INTEL_MAX_NEW_TOKENS_EN=%s is not a whole number of tokens from 1 to 448; using the default "
        "for the device and model (224, or 448 for large-v3-turbo on a GPU).",
        raw,
    )
    return None


def _token_cap(name: str, default: int) -> int:
    """A whole number of tokens from 1 to 448 (Whisper's own limit); anything else is ``default``, with a warning."""
    value = config_paths.float_env(name, default, minimum=1, maximum=448)
    if value != int(value):
        logger.warning("[Config] %s=%s is not a whole number of tokens; using the default %d.", name, value, default)
        return default
    return int(value)


#: The most tokens greedy or beam decoding may produce in one 30 s window
#: (``max_new_tokens``; OpenVINO GenAI gives every window its own generation), for requests
#: in English and in any other language (intel_tokens). 448, Whisper's own limit, is no cap.
#:
#: A window that loops runs on to the cap, and with word timestamps the worker keeps the GPU
#: memory that run needed (openvinotoolkit/openvino.genai#5263). On CPU (docs/TUNING.md),
#: 17 English film clips never used more than 150 text tokens in a window, and at 224 every
#: English transcript came out identical while a looping clip generated 555 tokens instead
#: of 779, in 62 s instead of 97 s, and grew the process by 240 MiB instead of 1166 MiB.
#: Dense speech needs more: Russian at twice normal speed used up to 336 text tokens per
#: window, and at 256 lost about 40% of its words, so other languages keep 448.
#: On the Arc A380 (2026-12-15), though, 224 made 20 English windows 7.4% slower than 448
#: (16 of the 18 with speech slower), with the same text on 19; but at 448 a long film (film D)
#: left the worker at 6670 MiB, past the card's 5784 (window 8). So unset, English gets the
#: default for the device and model from intel_tokens.english_cap: 224 on the CPU and for
#: large-v3 on a GPU, 448 for large-v3-turbo on a GPU (window 9: the same text, 16% faster,
#: 2142 MiB after film D). A value set here wins on any device and model; values outside
#: 1-448, or not whole, are ignored with a warning.
INTEL_MAX_NEW_TOKENS_EN = _english_token_cap()
INTEL_MAX_NEW_TOKENS = _token_cap("INTEL_MAX_NEW_TOKENS", 448)

#: Seconds of zeros added after an INTEL chunk that ends past a 30 s window boundary, never
#: past the next boundary (intel_window_pad). Any padding keeps OpenVINO GenAI from decoding
#: a last window of a few samples, which crashed the word-timestamp pass (openvino.genai#5262).
#: Padding up to the next boundary (30, all-fixes' behaviour) also made GenAI decode one more
#: window of zeros on every measured plugin window, writing "Thank you." that is then dropped.
#: A short pad ends the audio before that window starts. 30 restores whole windows; 0 turns
#: padding off, and the crash can come back.
INTEL_WINDOW_PAD_SEC = config_paths.float_env("INTEL_WINDOW_PAD_SEC", 1.0, minimum=0.0, maximum=30.0)

#: Let beam search run on an Intel GPU instead of being clamped to greedy decoding.
#:
#: Opt-in. On the Arc A380 with openvino-genai 2026.3.1 every GPU beam request failed
#: ("iremote_tensor.hpp:32: Not Implemented" with word timestamps, "Logits batch size doesn't
#: match the number of beams" without); with 2026.5.1 it works. It stays off by default:
#: there it lowered WER on dialogue (an episode of show A 0.162 -> 0.123 against the human
#: subtitle) but lost lines on a children's show, roughly doubled the p90 line-start error and
#: took 1.5-1.8x as long (docs/TUNING.md). If beam search fails on a GPU with one of those
#: errors, intel_beam decodes the chunk again greedily and keeps the engine greedy; the
#: request then succeeds if that greedy decode does.
INTEL_GPU_BEAM_SEARCH = config_paths.bool_env("INTEL_GPU_BEAM_SEARCH", False)


#: Beam search's loop guard: no n-gram of this many tokens is decoded twice in one window
#: (OpenVINO GenAI's ``no_repeat_ngram_size``). 0 leaves it unset. Beam search cannot take
#: ``INTEL_REPETITION_PENALTY``, which OpenVINO GenAI rejects with it, and greedy decoding
#: ignores this one (measured on 2026.3.1), so each mode gets its own guard. Accepted: 0, or
#: a whole number from 3 to 20; 1 or 2 would ban ordinary repeated words and pairs ("of
#: the"), and anything else is unset.
def _ngram_size(name: str) -> int:
    value = config_paths.float_env(name, 0, minimum=0, maximum=20)
    return int(value) if value == int(value) and value not in (1, 2) else 0


INTEL_BEAM_NO_REPEAT_NGRAM_SIZE = _ngram_size("INTEL_BEAM_NO_REPEAT_NGRAM_SIZE")


def beam_search_runs_on(device: str) -> bool:
    """Whether the Intel engine may decode with beam search on ``device`` ("CPU", "GPU.0", ...)."""
    name = str(device or "").strip().upper()
    return name.startswith("CPU") or (INTEL_GPU_BEAM_SEARCH and name.startswith("GPU"))


#: What the engine decodes when ``vad_filter`` is on (``intel_compact``). ``compact`` (the
#: default) joins the padded speech regions, decodes that, and maps times back, as
#: faster-whisper does; ``mask`` zeroes non-speech in place and decodes the full timeline.
#: Anything other than ``mask`` is compact. Measured on the Arc A380 together with
#: INTEL_VAD_THRESHOLD=0.3 (docs/TUNING.md): mask mode fell into decoder loops over real
#: dialogue that compact mode does not.
INTEL_VAD_MODE = "mask" if os.environ.get("INTEL_VAD_MODE", "compact").strip().lower() == "mask" else "compact"

#: Silero threshold for the speech detection of an INTEL-WHISPER request: the decode mask,
#: region splitting, the decode of each gap clip, resume, and the after-decode speech check
#: (``runtime.vad_threshold``). Finding the gaps uses LD_VAD_THRESHOLD, as before. 0.3 lets
#: through quiet, narrated and music-backed speech that 0.5 left out; with compact mode it kept
#: 209 more spoken lines on ten titles for 10 more lines in silence. A deployment that set
#: VAD_THRESHOLD keeps that value here unless it also sets INTEL_VAD_THRESHOLD. Other engines
#: keep VAD_THRESHOLD.
INTEL_VAD_THRESHOLD = config_paths.float_env(
    "INTEL_VAD_THRESHOLD", config_paths.float_env("VAD_THRESHOLD", 0.3, minimum=0.0, maximum=1.0), minimum=0.0, maximum=1.0
)

#: Silence (seconds) put between joined speech regions in ``compact`` mode. Longer gaps read
#: to the decoder as a real pause, so it is less likely to start the next line where the
#: previous one ended; 0 joins regions back to back. Accepted range 0-3 s.
INTEL_COMPACT_GAP_SEC = config_paths.float_env("INTEL_COMPACT_GAP_SEC", 0.5, minimum=0.0, maximum=3.0)


def _optional_mb(name: str) -> Optional[int]:
    """A whole number of MiB (0-65536) from ``name``, or None when it is unset, empty or unusable."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not 0 <= value <= 65536:
        logger.warning("[Config] %s=%r is not a number of MiB in [0, 65536]; sizing it from the card instead.", name, raw)
        return None
    return int(value)


#: Recycle the isolated INTEL-WHISPER worker, at a request boundary, once the GPU memory it
#: holds (read from its own DRM fdinfo, the figure intel_gpu_top shows) reaches this many
#: MiB. With word timestamps, OpenVINO GenAI keeps the memory it needed for the longest token
#: run decoded in one 30 s window and never releases it (openvinotoolkit/openvino.genai#5263):
#: on an Arc A380 (6 GB) one clip with a 511-token repetition loop added 1.6 GB. Over hours of
#: requests a worker reached 7.3 GB, spilled into system memory, and decoding slowed from
#: about 0.1x to over 2x real time until a restart. Phrase-only requests hold flat (about
#: 3.6 GB). Unset (or empty), the limit is sized from the card: the memory OpenVINO reports
#: for the worker's GPU (GPU_DEVICE_TOTAL_MEM_SIZE) minus INTEL_WORKER_GPU_MEM_HEADROOM_MB,
#: or 5500 MiB (the A380 result) when the card's memory cannot be read or the GPU is
#: integrated (its reported memory is a share of system RAM; set a limit to suit the
#: machine). A value set here wins over all of these. Reaching the limit is not enough on
#: its own: the reading must also have grown at least 256 MiB above the lowest one since
#: load (worker_recycle.MIN_GROWTH_MB), so a limit below what the model alone needs does not
#: recycle the worker after every request.
#: Recycling costs one pipeline rebuild (about 5 s). 0 turns it off.
INTEL_WORKER_GPU_MEM_LIMIT_MB: Optional[int] = _optional_mb("INTEL_WORKER_GPU_MEM_LIMIT_MB")

#: With the limit sized from the card (INTEL_WORKER_GPU_MEM_LIMIT_MB unset), the MiB of the
#: card's reported memory kept free of the worker, for the driver and a video transcode
#: sharing the card (Plex, Jellyfin). The limit is the reported memory minus this, rounded:
#: an Arc A380 (6 GB) reports 5783.6 MiB, so the default gives it 5500 MiB, the limit
#: measured on that card; a card reporting 7800 MiB gets 7516, one reporting 15500 gets 15216.
INTEL_WORKER_GPU_MEM_HEADROOM_MB = int(config_paths.float_env("INTEL_WORKER_GPU_MEM_HEADROOM_MB", 284, minimum=0, maximum=65536))

#: Where the worker's GPU memory cannot be read (no DRM fdinfo), recycle it after this many
#: requests that asked for word timestamps instead. 0 turns it off.
INTEL_WORKER_RECYCLE_REQUESTS = int(config_paths.float_env("INTEL_WORKER_RECYCLE_REQUESTS", 50, minimum=0, maximum=100000))

#: Decode a lowercase stream again: three or more segments in a row with no capital and no
#: sentence punctuation, a window that started mid-sentence. On by default; ``false`` turns it
#: off. ``intel_flat_redecode``; measured in docs/TUNING.md ("Lowercase streams").
INTEL_FLAT_REDECODE = os.environ.get("INTEL_FLAT_REDECODE", "true").strip().lower() not in ("0", "false", "no", "off")

#: Decode a decoder loop (6+ identical segments of 2 s or less in a row) again as its own clip
#: (intel_loop_redecode). On by default; measured in docs/TUNING.md ("Decoder loops").
INTEL_LOOP_REDECODE = os.environ.get("INTEL_LOOP_REDECODE", "true").strip().lower() not in ("0", "false", "no", "off")

#: Decode a skipped stretch (8 s or more of kept speech with next to no words) again as its own
#: clip (intel_hole_redecode). On by default; ``false`` turns it off.
INTEL_HOLE_REDECODE = os.environ.get("INTEL_HOLE_REDECODE", "true").strip().lower() not in ("0", "false", "no", "off")

#: Decode FASTER-WHISPER's lowercase streams again as their own clip (fw_flat_redecode), with
#: INTEL_FLAT_REDECODE's tests plus at most 20% added words. On by default; ``false`` turns it off.
#: Measured in docs/TUNING.md ("Lowercase streams on FASTER-WHISPER").
FW_FLAT_REDECODE = os.environ.get("FW_FLAT_REDECODE", "true").strip().lower() not in ("0", "false", "no", "off")

#: Search a window again that FASTER-WHISPER closed on a short line with 8 s or more of sound left (fw_early_stop). None, when
#: it's unset: on for large-v3-turbo on the processor, where it was measured.
FW_EARLY_STOP_SEARCH = config_paths.switch_word(os.environ.get("FW_EARLY_STOP_SEARCH", ""))

#: A lowercase stream whose second decode doesn't pass keeps its words and times and takes that decode's capitals
#: and punctuation (flat_dress), instead of staying lowercase. On both engines. None, when it's unset: on for FASTER-WHISPER,
#: and for INTEL-WHISPER on the processor. On an Intel card its measured gain was too small.
FLAT_REDECODE_KEEP_WORDS = config_paths.switch_word(os.environ.get("FLAT_REDECODE_KEEP_WORDS", ""))


def intel_flat_redecode_keeps_words(device: str) -> bool:
    """FLAT_REDECODE_KEEP_WORDS for an INTEL-WHISPER model that runs on ``device``: "CPU", or a card."""
    return str(device).upper() == "CPU" if FLAT_REDECODE_KEEP_WORDS is None else FLAT_REDECODE_KEEP_WORDS


#: In-request GPU memory guard for English word-timestamp requests (intel_token_guard):
#: ``off`` (default), ``speed`` or ``bounded``. Between chunks it reads the worker's GPU memory;
#: a chunk ending at or over the recycle limit, and at least 256 MiB above the request's lowest
#: reading (the recycle's own growth rule), rebuilds the pipeline before the next chunk, so such
#: a spill lasts one chunk. ``speed`` decodes every chunk at 448 tokens per window;
#: ``bounded`` only while the card has INTEL_TOKEN_GUARD_LOOP_MB free above this worker's own
#: reading (other processes on the card aren't counted), else at
#: INTEL_TOKEN_GUARD_SAFE_CAP. A valid INTEL_MAX_NEW_TOKENS_EN, or a request's own max_new_tokens,
#: turns it off for that request. See docs/TUNING.md ("In-request memory guard").
_GUARD_MODES = ("off", "speed", "bounded")
INTEL_TOKEN_GUARD = os.environ.get("INTEL_TOKEN_GUARD", "").strip().lower() or _GUARD_MODES[0]
if INTEL_TOKEN_GUARD not in _GUARD_MODES:
    logger.warning("[Config] INTEL_TOKEN_GUARD=%s is not off, speed or bounded; the guard is off.", INTEL_TOKEN_GUARD)
    INTEL_TOKEN_GUARD = _GUARD_MODES[0]
#: GPU memory (MiB) a looping window at 448 tokens adds: about 1.5 GB on an Arc A380 (window 8, film D).
INTEL_TOKEN_GUARD_LOOP_MB = int(config_paths.float_env("INTEL_TOKEN_GUARD_LOOP_MB", 1600, minimum=0, maximum=65536))
#: The cap ``bounded`` falls back to when the card lacks room for a looping window at 448.
INTEL_TOKEN_GUARD_SAFE_CAP = _token_cap("INTEL_TOKEN_GUARD_SAFE_CAP", 224)
